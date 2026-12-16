"""Joint Heston / Bates calibration to multi-tenor FX smiles and the diagnostics of paper Sec. 9.4 (Table 9).

All prices are undiscounted, in the forward measure (domestic = foreign rate = 0, F a martingale); vols are decimal,
one basis point of vol is 1e-4. Parameter vectors: Heston (v0, kappa, theta, xi, rho), Bates adds (lam, mu_j, delta_j).
Optimisation runs in unconstrained-looking coordinates: log for the positive parameters, artanh for rho, raw for mu_j.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr
from scipy.special import gammaln
from scipy.stats import gamma

from src import config as cfg
from src.curvature import heston_curvature
from src.fx_smile import five_point_smile
from src.heston import BatesParams, HestonParams, cos_call_prices, cos_prices, forward_cf, gil_pelaez_call

BP = 1e-4
HESTON_NAMES = ("v0", "kappa", "theta", "xi", "rho")
BATES_NAMES = HESTON_NAMES + ("lam", "mu_j", "delta_j")
LOWER = np.array(cfg.EXP12_PARAM_LOWER)
UPPER = np.array(cfg.EXP12_PARAM_UPPER)
LOG_IDX = (0, 1, 2, 3, 5, 7)
RHO_IDX = 4
PENALTY_VOL = cfg.EXP12_PENALTY_VOL
MIN_PRICE = 1e-14
COS_N = cfg.EXP12_COS_N
COS_L = cfg.EXP12_COS_L


@dataclass(frozen=True)
class Quotes:
    """Five-point smiles at several tenors: T, F (n_tenor,), strikes, vols (n_tenor, 5), tol_proxy (n_tenor,)."""

    T: np.ndarray
    F: np.ndarray
    strikes: np.ndarray
    vols: np.ndarray
    tol: np.ndarray

    @property
    def n_tenor(self) -> int:
        """Number of tenors."""
        return self.T.size


def quotes_from_rows(rows: pd.DataFrame) -> Quotes:
    """Quotes of one pair-day from fx-smile rows (one per tenor, sorted by maturity T)."""
    rows = rows.sort_values("T")
    sk = [five_point_smile(r.atm, r.rr25, r.bf25, r.rr10, r.bf10, r.F, r.T) for r in rows.itertuples(index=False)]
    return Quotes(rows["T"].to_numpy(float), rows["F"].to_numpy(float), np.array([s[0] for s in sk]),
                  np.array([s[1] for s in sk]), rows["tol_proxy"].to_numpy(float))


def otm_black_vols(price: np.ndarray, F: np.ndarray, K: np.ndarray, T: np.ndarray, iters: int = 60) -> np.ndarray:
    """Vectorised Black vols of OTM prices (call for K >= F, put below): safeguarded Newton on a bisection bracket.

    Prices are floored at MIN_PRICE * F and capped just below the sup of the OTM price so that the inversion always exists.
    Iteration stops when the largest update is below 1e-14.
    """
    s = np.where(K >= F, 1.0, -1.0)
    kk = np.log(F / K)
    sq = np.sqrt(T)
    cap = np.where(K >= F, F, K) * (1.0 - 1e-12)
    price = np.clip(price, MIN_PRICE * F, cap)
    lo, hi = np.full(K.shape, 1e-5), np.full(K.shape, 10.0)
    vol = np.full(K.shape, 0.2)
    for _ in range(iters):
        sd = vol * sq
        d1 = kk / sd + 0.5 * sd
        f = s * (F * ndtr(s * d1) - K * ndtr(s * (d1 - sd))) - price
        vega = F * np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi) * sq
        lo, hi = np.where(f < 0, vol, lo), np.where(f >= 0, vol, hi)
        step = vol - f / np.maximum(vega, 1e-300)
        new = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
        done = np.max(np.abs(new - vol)) < 1e-14
        vol = new
        if done:
            break
    return vol


def model_vols(params: np.ndarray, q: Quotes, n_cos: int = COS_N, cos_l: float = COS_L) -> np.ndarray:
    """Model Black vols at the quote strikes, shape (n_tenor, 5); non-finite model values map to PENALTY_VOL."""
    cls = BatesParams if len(params) == 8 else HestonParams
    price = np.empty_like(q.vols)
    with np.errstate(all="ignore"):
        for i in range(q.n_tenor):
            cf = forward_cf(q.T[i], cls(*params))
            price[i] = cos_prices(q.F[i], q.strikes[i], q.T[i], cf, q.strikes[i] >= q.F[i], n_cos, cos_l)
        ok = np.isfinite(price)
        F, T = np.broadcast_to(q.F[:, None], price.shape), np.broadcast_to(q.T[:, None], price.shape)
        vol = otm_black_vols(np.where(ok, price, 1.0), F, q.strikes, T)
    return np.where(ok, vol, PENALTY_VOL)


def to_free(params: np.ndarray) -> np.ndarray:
    """Optimisation coordinates of a parameter vector (log / artanh / raw)."""
    x = np.array(params, float)
    idx = [i for i in LOG_IDX if i < len(x)]
    x[idx] = np.log(x[idx])
    x[RHO_IDX] = np.arctanh(x[RHO_IDX])
    return x


def from_free(x: np.ndarray) -> np.ndarray:
    """Inverse of to_free."""
    p = np.array(x, float)
    idx = [i for i in LOG_IDX if i < len(p)]
    p[idx] = np.exp(p[idx])
    p[RHO_IDX] = np.tanh(p[RHO_IDX])
    return p


@dataclass(frozen=True)
class FitResult:
    """Calibrated parameters with the residual vector (model - market, vol units, flattened tenor-major)."""

    params: np.ndarray
    resid: np.ndarray
    n_eval: int

    @property
    def rms(self) -> float:
        """Unweighted RMS of all quotes (vol units)."""
        return float(np.sqrt(np.mean(self.resid**2)))

    def rms_per_tenor(self, q: Quotes) -> np.ndarray:
        """Unweighted RMS per tenor (vol units)."""
        return np.sqrt(np.mean(self.resid.reshape(q.vols.shape) ** 2, axis=1))


def residuals(params: np.ndarray, q: Quotes, n_cos: int = COS_N) -> np.ndarray:
    """Flattened model-minus-market vols."""
    return (model_vols(params, q, n_cos) - q.vols).ravel()


def local_fit(q: Quotes, start: np.ndarray, fixed: dict[int, float] | None = None, n_cos: int = COS_N,
              max_nfev: int = 200) -> FitResult:
    """Bounded least squares (trust-region reflective) in optimisation coordinates from one start.

    fixed maps parameter indices to values held constant (the start is overwritten there).
    """
    fixed = fixed or {}
    start = np.array(start, float)
    for i, v in fixed.items():
        start[i] = v
    n = len(start)
    free = np.array([i for i in range(n) if i not in fixed])
    lo, hi = to_free(LOWER[:n]), to_free(UPPER[:n])
    x_fixed = to_free(start)

    def embed(z: np.ndarray) -> np.ndarray:
        x = x_fixed.copy()
        x[free] = z
        return from_free(x)

    z0 = np.clip(x_fixed[free], lo[free] + 1e-9, hi[free] - 1e-9)
    sol = least_squares(lambda z: residuals(embed(z), q, n_cos), z0, bounds=(lo[free], hi[free]), diff_step=1e-5,
                        xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=max_nfev)
    return FitResult(embed(sol.x), sol.fun, sol.nfev)


def heston_start_grid(q: Quotes) -> list[np.ndarray]:
    """Global start grid: v0 / theta from the short / long ATM variance, kappa x xi x rho on a coarse grid."""
    atm = q.vols[:, 2]
    v0, th = atm[0] ** 2, atm[-1] ** 2
    return [np.array([a * v0, k, b * th, xi, rho]) for a in (0.8, 1.2) for b in (0.8, 1.2) for k in (0.5, 2.0, 6.0)
            for xi in (0.3, 0.8, 1.6) for rho in (-0.5, 0.0, 0.5)]


def fit_heston(q: Quotes, n_starts: int = cfg.EXP12_N_HESTON_STARTS, n_cos: int = COS_N) -> FitResult:
    """Joint Heston fit: coarse global grid, then local least squares from the n_starts best grid points; best kept."""
    grid = heston_start_grid(q)
    cost = [float(np.sum(residuals(p, q, n_cos) ** 2)) for p in grid]
    order = np.argsort(cost)[:n_starts]
    fits = [local_fit(q, grid[i], n_cos=n_cos) for i in order]
    best = min(fits, key=lambda f: f.rms)
    return FitResult(best.params, best.resid, sum(f.n_eval for f in fits) + len(grid))


def bates_starts(heston: np.ndarray) -> list[np.ndarray]:
    """Bates starts from a Heston solution: a near-nested start (tiny jumps) and three jump configurations.

    Each jump start lowers v0 and theta by a factor so that the total instantaneous variance stays comparable.
    """
    base = np.array(heston, float)
    starts = []
    for lam, mu, delta, shrink in ((0.01, 0.0, 0.01, 1.0), (0.3, -0.05, 0.1, 0.8), (1.5, 0.0, 0.04, 0.8),
                                   (0.1, -0.1, 0.2, 0.8)):
        h = base.copy()
        h[[0, 2]] *= shrink
        starts.append(np.concatenate([h, [lam, mu, delta]]))
    return starts


def fit_bates(q: Quotes, heston: np.ndarray, n_cos: int = COS_N) -> list[FitResult]:
    """Bates fits (8 free parameters) from several starts built on the Heston solution; sorted by RMS."""
    fits = [local_fit(q, s, n_cos=n_cos, max_nfev=300) for s in bates_starts(heston)]
    return sorted(fits, key=lambda f: f.rms)


def feller_ratio(params: np.ndarray) -> float:
    """Feller ratio 2 kappa theta / xi^2 (the variance process can hit zero iff it is below 1)."""
    _, kappa, theta, xi = params[:4]
    return float(2.0 * kappa * theta / xi**2)


def inside_tolerance(resid: np.ndarray, q: Quotes, tol: float | None = None) -> bool:
    """True iff every quote is within the tolerance: the smile's tol_proxy per tenor, or a common tol (vol units)."""
    band = np.broadcast_to(q.tol[:, None], q.vols.shape).ravel() if tol is None else tol
    return bool(np.all(np.abs(resid) <= band))


def jump_variance_share(params: np.ndarray) -> float:
    """Share of the instantaneous log-variance rate due to jumps: lam (mu_j^2 + delta^2) / (v0 + lam (mu_j^2 + delta^2))."""
    v0, lam, mu, delta = params[0], params[5], params[6], params[7]
    jump = lam * (mu**2 + delta**2)
    return float(jump / (v0 + jump))


def on_bound(params: np.ndarray, indices: tuple[int, ...] = (5, 7), frac: float = cfg.EXP12_BOUND_FRAC) -> bool:
    """True iff any listed parameter lies within frac of its (log-)range of a bound (log scale for positive parameters)."""
    for i in indices:
        lo, hi = (np.log(LOWER[i]), np.log(UPPER[i])) if i in LOG_IDX else (LOWER[i], UPPER[i])
        x = np.log(params[i]) if i in LOG_IDX else params[i]
        if not frac < (x - lo) / (hi - lo) < 1.0 - frac:
            return True
    return False


def soft_direction(params: np.ndarray, q: Quotes, n_cos: int = COS_N, step: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Eigen-decomposition of the smile-sensitivity metric G = J^T J of the model quotes wrt the Heston parameters.

    J is the central-difference Jacobian (vol units) in the log (v0, kappa, theta, xi) / artanh (rho) coordinates, so that
    all five directions are dimensionless relative changes. Returns (eigenvalues ascending, squared components of the
    softest unit eigenvector = norm shares per parameter, summing to one).
    """
    x0 = to_free(params[:5])
    cols = []
    for j in range(5):
        dx = np.zeros(5)
        dx[j] = step
        cols.append((model_vols(from_free(x0 + dx), q, n_cos) - model_vols(from_free(x0 - dx), q, n_cos)).ravel() / (2 * step))
    jac = np.array(cols).T
    w, v = np.linalg.eigh(jac.T @ jac)
    return w, v[:, 0] ** 2


def stationary_band(kappa: float, theta: float, xi: float, levels: tuple[float, float] = cfg.EXP12_STAT_BAND) -> np.ndarray:
    """Quantiles of the stationary CIR variance, Gamma(shape 2 kappa theta / xi^2, scale xi^2 / (2 kappa))."""
    return gamma.ppf(levels, 2.0 * kappa * theta / xi**2, scale=xi**2 / (2.0 * kappa))


def stationary_log_band(kappa: float, theta: float, xi: float, levels: tuple[float, float] = cfg.EXP12_STAT_BAND) -> np.ndarray:
    """Logs of the stationary variance quantiles; where the quantile underflows (shape << 1) the small-x gamma law
    P(X < x) = (x / scale)^a / Gamma(a + 1) is inverted in logs instead."""
    a, scale = 2.0 * kappa * theta / xi**2, xi**2 / (2.0 * kappa)
    q = gamma.ppf(levels, a, scale=scale)
    asym = (np.log(levels) + gammaln(a + 1.0)) / a + np.log(scale)
    return np.where(q > 1e-300, np.log(np.maximum(q, 1e-300)), asym)


def curvature_log_spread(params: np.ndarray) -> float:
    """log(K(v_lo) / K(v_hi)) = log(v_hi / v_lo) over the stationary 1%-99% band, K = -xi^2 / (2 v) (src.curvature)."""
    lo, hi = stationary_log_band(*params[1:4])
    return float(hi - lo)


def curvature_spread(params: np.ndarray) -> float:
    """K(v_lo) / K(v_hi) = v_hi / v_lo over the stationary 1%-99% band (may overflow to inf for tiny Feller ratios)."""
    return float(np.exp(curvature_log_spread(params)))


def profile_fixed(q: Quotes, best: np.ndarray, index: int, grid: np.ndarray, n_cos: int = COS_N,
                  rescale_ridge: bool = False) -> list[FitResult]:
    """Refit all other parameters with parameter `index` fixed at each grid value (ascending), warm started.

    Two starts per grid point: the previous grid solution and the global optimum `best`; the better is kept.
    With rescale_ridge (Bates delta profile) the jump intensity of the `best` start is rescaled by (delta*/delta)^2.
    """
    out: list[FitResult] = []
    prev = np.array(best, float)
    for g in grid:
        starts = [prev.copy(), np.array(best, float)]
        if rescale_ridge:
            starts[1][5] = np.clip(best[5] * (best[7] / g) ** 2, LOWER[5], UPPER[5])
        fits = [local_fit(q, s, {index: float(g)}, n_cos) for s in starts]
        out.append(min(fits, key=lambda f: f.rms))
        prev = out[-1].params
    return out


def cos_vs_gil_pelaez(case: tuple[float, ...], n_cos: int, cos_l: float = COS_L, F: float = 1.0,
                      z_strikes: tuple[float, ...] = (-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5)) -> float:
    """Max relative call-price difference between COS (n_cos terms, width cos_l) and Gil-Pelaez quadrature for one Heston / Bates case.

    case = (v0, kappa, theta, xi, rho, lam, mu_j, delta_j, T); a case with lam = 0 is priced with the Heston CF. Strikes
    are F exp(z sqrt(theta T)) for z in z_strikes (the 10-delta wings sit at |z| ~ 1.3).
    """
    *p, T = case
    params = BatesParams(*p) if p[5] > 0 else HestonParams(*p[:5])
    cf = forward_cf(T, params)
    K = F * np.exp(np.array(z_strikes) * np.sqrt(p[2] * T))
    cos, gp = cos_call_prices(F, K, T, cf, n_cos, cos_l), gil_pelaez_call(F, K, T, cf)
    return float(np.max(np.abs(cos - gp) / gp))


def reference_rms(params: np.ndarray, q: Quotes) -> float:
    """Unweighted RMS (vol units) of a parameter vector priced with the wide high-resolution COS reference settings."""
    res = (model_vols(params, q, cfg.EXP12_COS_N_REFERENCE, cfg.EXP12_COS_L_REFERENCE) - q.vols).ravel()
    return float(np.sqrt(np.mean(res**2)))
