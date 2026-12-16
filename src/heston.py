"""Heston and Bates characteristic functions, COS pricer, Gil-Pelaez reference, Monte Carlo and CIR quantiles.

All option prices are undiscounted, in the forward measure: F = forward, X = log(S_T/F), E[exp(X)] = 1.
Characteristic functions are of X (r = q = 0, the default) or of log(S_T/S_0) (r, q given).
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr
from scipy.stats import ncx2

from src.black import black_price, implied_vol

CF = Callable[[np.ndarray], np.ndarray]


class HestonParams(NamedTuple):
    """Heston parameters: initial variance, mean-reversion speed, long-run variance, vol of variance, correlation."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float


class BatesParams(NamedTuple):
    """Heston parameters plus Merton jumps: intensity lam, mean log-jump mu_j, log-jump std delta_j."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float
    lam: float
    mu_j: float
    delta_j: float


def heston_cf(u: np.ndarray | complex, T: float, v0: float, kappa: float, theta: float, xi: float, rho: float,
              r: float = 0.0, q: float = 0.0) -> np.ndarray:
    """CF E[exp(iu log(S_T/S_0))] of the Heston model, 'little trap' form (Albrecher et al. 2007).

    u may be complex. With r = q = 0 this is the CF of X = log(S_T/F).
    """
    u = np.asarray(u, complex)
    b = kappa - rho * xi * 1j * u
    d = np.sqrt(b**2 + xi**2 * (1j * u + u**2))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = 1j * u * (r - q) * T + kappa * theta / xi**2 * ((b - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    D = (b - d) / xi**2 * (1.0 - e) / (1.0 - g * e)
    return np.exp(C + D * v0)


def bates_cf(u: np.ndarray | complex, T: float, v0: float, kappa: float, theta: float, xi: float, rho: float,
             lam: float, mu_j: float, delta_j: float, r: float = 0.0, q: float = 0.0) -> np.ndarray:
    """Bates CF: Heston times Merton log-normal jumps compensated so that the forward is preserved."""
    u = np.asarray(u, complex)
    jump = np.exp(1j * u * mu_j - 0.5 * delta_j**2 * u**2) - 1.0
    comp = np.exp(mu_j + 0.5 * delta_j**2) - 1.0
    return heston_cf(u, T, v0, kappa, theta, xi, rho, r, q) * np.exp(lam * T * (jump - 1j * u * comp))


def forward_cf(T: float, params: HestonParams | BatesParams) -> CF:
    """CF of X = log(S_T/F) as a callable of u for a Heston or Bates parameter tuple."""
    if isinstance(params, BatesParams):
        return lambda u: bates_cf(u, T, *params)
    return lambda u: heston_cf(u, T, *params)


def cumulants_from_cf(cf: CF, radius: float = 0.3, n_points: int = 64) -> tuple[float, float, float]:
    """Cumulants (c1, c2, c4) of X from the log-CF on a small circle |u| = radius (Cauchy integral, FFT-free).

    Requires the CF to be analytic on the disc, which holds for the Heston/Bates parameters used here.
    """
    th = 2.0 * np.pi * np.arange(n_points) / n_points
    log_cf = np.log(cf(radius * np.exp(1j * th)))
    out = []
    for n, fact in ((1, 1.0), (2, 2.0), (4, 24.0)):
        # log phi(u) = sum_n kappa_n (iu)^n / n!  =>  kappa_n = n! i^{-n} [u^n] log phi
        coef = np.mean(log_cf * np.exp(-1j * n * th)) / radius**n
        out.append(float(np.real(fact * coef / (1j) ** n)))
    return out[0], out[1], out[2]


def _chi_psi(k: np.ndarray, a: np.ndarray, b: np.ndarray, c: float, d: float) -> tuple[np.ndarray, np.ndarray]:
    """COS payoff integrals chi_k(c,d) = int e^y cos(kpi(y-a)/(b-a)) dy and psi_k(c,d) = int cos(...) dy (Fang-Oosterlee 2008)."""
    w = k * np.pi / (b - a)
    ac, ad = w * (c - a), w * (d - a)
    chi = (np.cos(ad) * np.exp(d) - np.cos(ac) * np.exp(c) + w * np.sin(ad) * np.exp(d) - w * np.sin(ac) * np.exp(c)) / (1.0 + w**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(k == 0, d - c, (np.sin(ad) - np.sin(ac)) / w)
    return chi, psi




def cos_prices(F: float, K: np.ndarray, T: float, cf: CF, is_call: np.ndarray | bool = True, N: int = 2**11,
               L: float = 12.0) -> np.ndarray:
    """Undiscounted COS prices (Fang and Oosterlee 2008) of calls (or puts) on forward F for strikes K.

    cf is the CF of X = log(S_T/F). Truncation [a, b] = x + c1 -/+ L sqrt(c2 + sqrt(c4)), x = log(F/K), from the cumulants
    of X. is_call may be a boolean array (per strike) so that OTM options are priced directly, without cancellation.
    """
    K = np.atleast_1d(np.asarray(K, float))
    is_call = np.broadcast_to(np.asarray(is_call, bool), K.shape)
    c1, c2, c4 = cumulants_from_cf(cf)
    half = L * np.sqrt(c2 + np.sqrt(abs(c4)))
    x = np.log(F / K)
    a = (x + c1 - half)[:, None]
    b = (x + c1 + half)[:, None]
    k = np.arange(N)[None, :]
    w = k * np.pi / (2.0 * half)
    phi = cf(w)
    series = np.real(phi * np.exp(1j * w * (x[:, None] - a)))
    series[:, 0] *= 0.5
    chi_c, psi_c = _chi_psi(k, a, b, 0.0, np.broadcast_to(b, a.shape))
    chi_p, psi_p = _chi_psi(k, a, b, np.broadcast_to(a, a.shape), 0.0)
    payoff = np.where(is_call[:, None], chi_c - psi_c, psi_p - chi_p)
    return K * (2.0 / (2.0 * half)) * np.sum(series * payoff, axis=1)


def cos_call_prices(F: float, K: np.ndarray, T: float, cf: CF, N: int = 2**11, L: float = 12.0) -> np.ndarray:
    """Undiscounted COS call prices for strikes K (see cos_prices)."""
    return cos_prices(F, K, T, cf, True, N, L)


def _otm_black_price(F: float, K: float, T: float, vol: float) -> float:
    """Out-of-the-money Black price (call for K >= F, put otherwise) evaluated with log-CDFs, accurate for tiny prices."""
    sd = vol * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    s = 1.0 if K >= F else -1.0
    return float(s * (F * np.exp(log_ndtr(s * d1)) - K * np.exp(log_ndtr(s * d2))))


def otm_implied_vol(price: float, F: float, K: float, T: float) -> float:
    """Black implied vol of an OTM option price, solved on log prices so that prices down to ~1e-300 are resolved."""
    f = lambda vol: np.log(_otm_black_price(F, K, T, vol)) - np.log(price)
    with np.errstate(divide="ignore"):
        return float(brentq(f, 1e-3, 5.0, xtol=1e-14, rtol=1e-14))


def implied_vols_from_cf(F: float, K: np.ndarray, T: float, cf: CF) -> np.ndarray:
    """Black implied vols of OTM options (damped-contour Carr-Madan prices; calls for K >= F, puts below).

    Strikes whose OTM price underflows (<= 0) return NaN.
    """
    K = np.atleast_1d(np.asarray(K, float))
    price = carr_madan_otm(F, K, T, cf)
    out = np.full(K.shape, np.nan)
    ok = price > 0.0
    out[ok] = [otm_implied_vol(p, F, k, T) for p, k in zip(price[ok], K[ok])]
    return out


def heston_implied_vols(F: float, K: np.ndarray, T: float, params: HestonParams) -> np.ndarray:
    """Exact Heston implied volatilities at strikes K."""
    return implied_vols_from_cf(F, K, T, forward_cf(T, HestonParams(*params)))


def bates_implied_vols(F: float, K: np.ndarray, T: float, params: BatesParams) -> np.ndarray:
    """Exact Bates implied volatilities at strikes K."""
    return implied_vols_from_cf(F, K, T, forward_cf(T, BatesParams(*params)))


_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def _panel_nodes(lo: float, hi: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    edges = np.arange(lo, hi + width, width)
    mid, h = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
    return (mid[:, None] + h[:, None] * _GL_X).ravel(), (h[:, None] * _GL_W).ravel()


def gil_pelaez_call(F: float, K: np.ndarray, T: float, cf: CF, panel: float = 2.0, tol: float = 1e-20) -> np.ndarray:
    """Undiscounted call prices F P1 - K P2 by Gil-Pelaez inversion with composite Gauss-Legendre quadrature.

    P2 = 1/2 + 1/pi int_0^inf Re[e^{-iu k} phi(u)/(iu)] du, P1 the same with phi(u - i) (phi(-i) = 1, forward measure),
    k = log(K/F). The upper limit grows until |phi| < tol. Independent of the COS series.
    """
    K = np.atleast_1d(np.asarray(K, float))
    upper = panel
    while max(abs(cf(np.array([upper]))[0]), abs(cf(np.array([upper]) - 1j)[0])) > tol and upper < 1e5:
        upper *= 1.5
    u, w = _panel_nodes(0.0, upper, panel)
    phi2, phi1 = cf(u), cf(u - 1j)
    out = np.empty(K.shape)
    for i, k_ in enumerate(np.log(K / F)):
        ph = np.exp(-1j * u * k_) / (1j * u)
        P2 = 0.5 + np.sum(w * np.real(ph * phi2)) / np.pi
        P1 = 0.5 + np.sum(w * np.real(ph * phi1)) / np.pi
        out[i] = F * P1 - K[i] * P2
    return out


def cir_variance_quantiles(v0: float, kappa: float, theta: float, xi: float, T: float, qs: np.ndarray | float) -> np.ndarray:
    """Quantiles of the exact CIR transition of the Heston variance: v_T = c chi'^2_d(lambda) (scipy.stats.ncx2).

    c = xi^2 (1 - e^{-kappa T})/(4 kappa), d = 4 kappa theta/xi^2, lambda = v0 e^{-kappa T}/c.
    """
    c = xi**2 * (1.0 - np.exp(-kappa * T)) / (4.0 * kappa)
    dof = 4.0 * kappa * theta / xi**2
    nc = v0 * np.exp(-kappa * T) / c
    return c * ncx2.ppf(np.asarray(qs, float), dof, nc)


def heston_mc_call(F: float, K: np.ndarray, T: float, params: HestonParams, n_paths: int, n_steps: int,
                   seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo undiscounted call prices and standard errors for the Heston model (forward measure, F = S_0).

    The variance is sampled from its exact CIR transition (non-central chi-square); log S uses the trapezoidal rule for the
    integrated variance (Andersen 2008 scheme with gamma_1 = gamma_2 = 1/2) with a per-step conditional martingale correction.
    Antithetic normals for the price shocks. Returns (price, standard error) per strike.
    """
    v0, kappa, theta, xi, rho = params
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    c = xi**2 * (1.0 - np.exp(-kappa * dt)) / (4.0 * kappa)
    dof = 4.0 * kappa * theta / xi**2
    decay = np.exp(-kappa * dt)
    half = n_paths // 2
    logS = np.zeros(2 * half)
    v = np.full(2 * half, v0)
    k1 = 0.5 * dt * (kappa * rho / xi - 0.5) - rho / xi
    k2 = 0.5 * dt * (kappa * rho / xi - 0.5) + rho / xi
    k3 = 0.5 * dt * (1.0 - rho**2)
    a_coef = k2 + 0.5 * k3
    assert 1.0 - 2.0 * a_coef * c > 0.0
    for _ in range(n_steps):
        v_new = c * rng.noncentral_chisquare(dof, v * decay / c)
        z = rng.standard_normal(half)
        z = np.concatenate([z, -z])
        # k0 chosen per path so that E[exp(increment) | v] = 1 using the closed-form MGF of the CIR transition
        log_mgf = -0.5 * dof * np.log(1.0 - 2.0 * a_coef * c) + a_coef * v * decay / (1.0 - 2.0 * a_coef * c)
        k0 = -((k1 + 0.5 * k3) * v + log_mgf)
        logS += k0 + k1 * v + k2 * v_new + np.sqrt(k3 * (v + v_new)) * z
        v = v_new
    ST = F * np.exp(logS)
    K = np.atleast_1d(np.asarray(K, float))
    payoff = np.maximum(ST[None, :] - K[:, None], 0.0)
    return payoff.mean(axis=1), payoff.std(axis=1, ddof=1) / np.sqrt(ST.size)


def carr_madan_otm(F: float, K: np.ndarray, T: float, cf: CF, panel: float = 2.0, tol: float = 1e-22) -> np.ndarray:
    """Undiscounted out-of-the-money option prices (call for K >= F, put for K < F) by Fourier inversion on a damping contour.

    price = F e^{-a k}/(2 pi) int e^{-iuk} psi(u) du, psi(u) = phi(u - i(a+1))/(a^2 + a - u^2 + i(2a+1)u), k = log(K/F),
    phi the characteristic function of log(S_T/F) (Carr and Madan 1999). The contour a > 0 prices the call, a < -1 the
    put; a is chosen per strike to minimise the integrand at u = 0, so deep out-of-the-money prices keep full relative
    accuracy (the Gil-Pelaez F P1 - K P2 form and COS lose it by cancellation / absolute truncation error).
    """
    K = np.atleast_1d(np.asarray(K, float))
    grids = {1: np.linspace(0.05, 40.0, 800), -1: np.linspace(-40.0, -1.05, 800)}
    log_a0 = {}
    for side, alphas in grids.items():
        with np.errstate(all="ignore"):
            phi0 = cf(-1j * (alphas + 1.0))
        ok = np.isfinite(phi0) & (np.abs(phi0.imag) < 1e-9 * np.abs(phi0.real)) & (phi0.real > 0)
        log_a0[side] = (ok, np.where(ok, np.log(np.where(ok, phi0.real, 1.0)) - np.log(alphas * (alphas + 1.0)), np.inf))
    out = np.empty(K.shape)
    for i, k_ in enumerate(np.log(K / F)):
        side = 1 if k_ >= 0 else -1
        ok, val = log_a0[side]
        a = grids[side][np.argmin(np.where(ok, val - grids[side] * k_, np.inf))]
        upper = panel
        while abs(cf(np.array([upper]) - 1j * (a + 1.0))[0]) / upper**2 > tol and upper < 1e5:
            upper *= 1.5
        u, w = _panel_nodes(-upper, upper, panel)
        psi = cf(u - 1j * (a + 1.0)) / (a**2 + a - u**2 + 1j * (2.0 * a + 1.0) * u)
        out[i] = F * np.exp(-a * k_) * np.sum(w * np.real(np.exp(-1j * u * k_) * psi)) / (2.0 * np.pi)
    return out
