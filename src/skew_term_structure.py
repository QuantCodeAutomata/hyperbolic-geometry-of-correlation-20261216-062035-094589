"""Maturity structure of the SABR skew S_T = rho_T nu_T / 2: power law vs lambda-SABR (paper Sec. 9.4).

All fits are done in log|S| space on a few maturities (three per day). Power law S(T) = c T^-gamma: OLS in log-log.
One-factor mean-reverting (lambda-)SABR S(T) = a h(lambda T), h(z) = 2 (z - 1 + e^-z) / z^2: for a given lambda, log|a| is the
mean log-residual (closed-form profile), lambda is found by a bounded 1-D search over log lambda. The fit quality is the RMS of
the log|S| residuals over the maturities (same denominator for both families).
"""

from dataclasses import dataclass
from math import factorial

import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import minimize_scalar

from src import config as cfg
from src.curvature import NU, RHO, SIGMA, X, metric_from_diffusion
from src.fx_smile import BP, five_point_smile, fit_sabr_beta1

_SERIES_Z = 0.5
_SERIES_TERMS = 24
_SERIES_COEF = np.array([2.0 * (-1.0) ** k / factorial(k + 2) for k in range(_SERIES_TERMS)])


def h_function(z: np.ndarray | float) -> np.ndarray:
    """h(z) = 2 (z - 1 + exp(-z)) / z^2 for z >= 0, h(0) = 1.

    Below z = 0.5 the Taylor series sum_k 2 (-z)^k / (k + 2)! is used, above it the closed form with expm1.
    """
    z = np.asarray(z, dtype=float)
    assert np.all(z >= 0.0), "h is defined for z >= 0"
    small = z < _SERIES_Z
    zs = np.where(small, z, 0.0)
    zl = np.where(small, 1.0, z)
    series = np.polynomial.polynomial.polyval(zs, _SERIES_COEF)
    return np.where(small, series, 2.0 * (zl + np.expm1(-zl)) / zl**2)


def lambda_sabr_skew(T: np.ndarray, a: float, lam: float) -> np.ndarray:
    """lambda-SABR skew curve S(T) = a h(lambda T)."""
    return a * h_function(lam * np.asarray(T, dtype=float))


def power_law_skew(T: np.ndarray, c: float, gamma: float) -> np.ndarray:
    """Power-law skew curve S(T) = c T^-gamma."""
    return c * np.asarray(T, dtype=float) ** (-gamma)


def lambda_sabr_sde() -> tuple[sp.Matrix, sp.Matrix, tuple[sp.Symbol, ...]]:
    """(drift, diffusion matrix, coordinates) of the lambda-SABR in the chart (x = log F, sigma).

    dx = -sigma^2/2 dt + sigma dW1, dsigma = -lambda (sigma - theta) dt + nu sigma dW2, d<W1, W2> = rho dt.
    """
    lam, theta = sp.symbols("lambda theta", positive=True)
    drift = sp.Matrix([-SIGMA**2 / 2, -lam * (SIGMA - theta)])
    diffusion = sp.Matrix([[SIGMA**2, RHO * NU * SIGMA**2], [RHO * NU * SIGMA**2, NU**2 * SIGMA**2]])
    return drift, diffusion, (X, SIGMA)


def lambda_sabr_metric() -> sp.Matrix:
    """Metric g = a^-1 of the lambda-SABR: built from the diffusion matrix only, the mean-reversion drift does not enter."""
    _, diffusion, _ = lambda_sabr_sde()
    return metric_from_diffusion(diffusion)


@dataclass
class PowerFit:
    """Power-law fit S = c T^-gamma (c carries the sign of the skew); rmse is the RMS of the log|S| residuals."""

    c: float
    gamma: float
    rmse: float


@dataclass
class LambdaFit:
    """lambda-SABR fit S = a h(lambda T); at_bound flags lambda at an edge of the search interval."""

    a: float
    lam: float
    rmse: float
    at_bound: bool


def fit_power_law(T: np.ndarray, S: np.ndarray) -> PowerFit:
    """OLS of log|S| on log T; all skews must share one sign."""
    sign = _common_sign(S)
    slope, intercept = np.polyfit(np.log(T), np.log(np.abs(S)), 1)
    resid = np.log(np.abs(S)) - (intercept + slope * np.log(T))
    return PowerFit(sign * float(np.exp(intercept)), float(-slope), float(np.sqrt(np.mean(resid**2))))


def _common_sign(S: np.ndarray) -> float:
    assert np.all(S != 0.0) and (np.all(S > 0) or np.all(S < 0)), "skews must be non-zero and share one sign"
    return float(np.sign(S[0]))


def _profile(log_lam: float, T: np.ndarray, log_s: np.ndarray) -> tuple[float, float]:
    """(sum of squared residuals, log|a|) at given log lambda; log|a| is the mean residual log|S| - log h(lambda T)."""
    resid = log_s - np.log(h_function(np.exp(log_lam) * T))
    log_a = float(np.mean(resid))
    return float(np.sum((resid - log_a) ** 2)), log_a


def fit_lambda_sabr(
    T: np.ndarray,
    S: np.ndarray,
    bounds: tuple[float, float] = cfg.EXP13_LAMBDA_BOUNDS,
    n_grid: int = cfg.EXP13_LAMBDA_GRID,
) -> LambdaFit:
    """Fit S = a h(lambda T) in log|S| space with a free and lambda in ``bounds``.

    Grid search over log lambda followed by a bounded Brent refinement inside the bracketing grid cells; log|a| is profiled
    out exactly. Returns the global grid minimum if it is at an edge of the interval.
    """
    sign = _common_sign(S)
    log_s = np.log(np.abs(S))
    grid = np.linspace(np.log(bounds[0]), np.log(bounds[1]), n_grid)
    sse = np.array([_profile(g, T, log_s)[0] for g in grid])
    i = int(np.argmin(sse))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
    best = minimize_scalar(lambda g: _profile(g, T, log_s)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
    log_lam = float(best.x) if best.fun <= sse[i] else float(grid[i])
    sse_best, log_a = _profile(log_lam, T, log_s)
    at_bound = bool(i in (0, n_grid - 1) and abs(log_lam - grid[i]) < 1e-3)
    return LambdaFit(sign * float(np.exp(log_a)), float(np.exp(log_lam)), float(np.sqrt(sse_best / T.size)), at_bound)


def fit_smile_row(row: pd.Series) -> dict[str, float]:
    """Beta = 1 SABR fit of one five-quote smile row: alpha, nu, rho, rms (bp of vol) and skew S = rho nu / 2."""
    strikes, vols = five_point_smile(row["atm"], row["rr25"], row["bf25"], row["rr10"], row["bf10"], row["F"], row["T"])
    (alpha, nu, rho), rms = fit_sabr_beta1(strikes, vols, row["F"], row["T"])
    return {"alpha": float(alpha), "nu": float(nu), "rho": float(rho), "rms_bp": rms / BP, "skew": float(rho * nu / 2.0)}


def fit_smiles(smiles: pd.DataFrame) -> pd.DataFrame:
    """Per-row SABR fits of a smile table (columns date, pair, tenor, atm, rr25, bf25, rr10, bf10, F, T)."""
    fits = pd.DataFrame([fit_smile_row(r) for _, r in smiles.iterrows()], index=smiles.index)
    return pd.concat([smiles[["date", "pair", "tenor", "T"]], fits], axis=1)


def aligned_days(smiles: pd.DataFrame, tenors: tuple[str, ...]) -> pd.DataFrame:
    """Rows of ``smiles`` belonging to (pair, date) days that have every tenor in ``tenors`` (strict alignment)."""
    n = smiles[smiles["tenor"].isin(tenors)].groupby(["pair", "date"])["tenor"].transform("nunique")
    return smiles[smiles["tenor"].isin(tenors) & (n == len(tenors))]


def skew_panel(fits: pd.DataFrame, tenors: tuple[str, ...]) -> pd.DataFrame:
    """One row per aligned (pair, date): columns T_<tenor>, skew_<tenor>, rms_bp_<tenor>."""
    wide = fits[fits["tenor"].isin(tenors)].pivot(index=["pair", "date"], columns="tenor", values=["T", "skew", "rms_bp"])
    wide = wide.dropna()
    panel = pd.DataFrame({f"{k}_{t}": wide[(k, t)] for k in ("T", "skew", "rms_bp") for t in tenors})
    return panel.reset_index()


def same_sign(skews: np.ndarray) -> np.ndarray:
    """Boolean mask of rows (days) whose skews are all non-zero with one common sign."""
    return np.all(skews > 0, axis=1) | np.all(skews < 0, axis=1)


def compare_families(T: np.ndarray, skews: np.ndarray) -> pd.DataFrame:
    """Fit both families to every row of ``skews`` (n_days x n_tenors, one sign per row) at maturities T (same shape).

    Columns: rmse_power, gamma, c, rmse_lambda, a, lam, lam_at_bound, power_wins (strictly lower log-RMSE).
    """
    rows = []
    for t, s in zip(T, skews):
        p, q = fit_power_law(t, s), fit_lambda_sabr(t, s)
        rows.append({"rmse_power": p.rmse, "gamma": p.gamma, "c": p.c, "rmse_lambda": q.rmse, "a": q.a, "lam": q.lam,
                     "lam_at_bound": q.at_bound, "power_wins": p.rmse < q.rmse})
    return pd.DataFrame(rows)


def synthetic_skews(kind: str, n: int, T: tuple[float, ...], rng: np.random.Generator) -> tuple[np.ndarray, pd.DataFrame]:
    """Noise-free skew curves from a power law ('power') or the lambda-SABR ('lambda') with random parameters.

    Returns (skews, true parameters) with columns gamma, c or a, lam.
    """
    Tv = np.asarray(T, dtype=float)
    if kind == "power":
        gamma = rng.uniform(*cfg.EXP13_SYNTH_GAMMA, n)
        c = rng.uniform(*cfg.EXP13_SYNTH_A, n) * 0.5 ** gamma
        return np.array([power_law_skew(Tv, ci, gi) for ci, gi in zip(c, gamma)]), pd.DataFrame({"gamma": gamma, "c": c})
    assert kind == "lambda"
    a = rng.uniform(*cfg.EXP13_SYNTH_A, n)
    lam = np.exp(rng.uniform(*np.log(cfg.EXP13_SYNTH_LAMBDA), n))
    return np.array([lambda_sabr_skew(Tv, ai, li) for ai, li in zip(a, lam)]), pd.DataFrame({"a": a, "lam": lam})
