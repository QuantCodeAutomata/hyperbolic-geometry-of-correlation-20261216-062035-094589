"""Least-squares fits of the leading-order geometric smile of the vol-elasticity family (paper Sec. 9.3).

Family: beta = 1, x = log F, d sigma = nu sigma^p dW_2 with correlation rho. The leading-order smile is
sigma_BS(k) = |k| / d(k), k = log(K/F). The scaling sigma -> sigma0 sigma reduces it to a function of
(k / sigma0, nu_eff = nu sigma0^(p-1), rho): sigma_BS(k; sigma0, nu, rho) = sigma0 f(k / sigma0; nu_eff, rho).
All vols are decimal; one basis point of vol is 1e-4.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from src import config as cfg
from src.geodesics import distance_to_strike_line_p_family, geometric_smile_p_family
from src.hyperbolic import sabr_distance

BP = 1e-4
INVALID_RESIDUAL = 1.0


@dataclass
class PFit:
    """Fit of one smile at fixed p: parameters, RMS (vol units) and the fitted vols at the quotes."""

    p: float
    sigma0: float
    nu_eff: float
    rho: float
    rms: float
    fitted: np.ndarray

    @property
    def nu(self) -> float:
        """Vol-of-vol nu = nu_eff sigma0^(1 - p) of the unscaled family."""
        return self.nu_eff * self.sigma0 ** (1.0 - self.p)


def reduced_smile(sigma0: float, nu_eff: float, rho: float, p: float, k: np.ndarray) -> np.ndarray:
    """Smile sigma0 f(k / sigma0; nu_eff, rho) computed from the unit-vol solver (scaling reduction)."""
    return sigma0 * geometric_smile_p_family(1.0, np.asarray(k, float) / sigma0, nu_eff, rho, p)


def smile_from_params(sigma0: float, nu_eff: float, rho: float, p: float, k: np.ndarray) -> np.ndarray:
    """Geometric smile at log-moneyness k for the effective parameters (sigma0, nu_eff, rho)."""
    return geometric_smile_p_family(sigma0, np.asarray(k, float), nu_eff * sigma0 ** (1.0 - p), rho, p)


def _residuals(x: np.ndarray, p: float, k: np.ndarray, vols: np.ndarray) -> np.ndarray:
    res = smile_from_params(x[0], x[1], x[2], p, k) - vols
    # For p > 1 and large nu_eff the strike line is out of reach of the shooting solver (NaN): such parameters are penalised.
    return np.where(np.isfinite(res), res, INVALID_RESIDUAL)


def fit_p_family(k: np.ndarray, vols: np.ndarray, p: float, starts: list[np.ndarray] | None = None) -> PFit:
    """Fit (sigma0, nu_eff, rho) to quotes (log-moneyness k, vols) at fixed p; best of several starts.

    Unweighted least squares (scipy.optimize.least_squares, trust-region reflective with bounds).
    Default starts: sigma0 = vol at the strike closest to the money, grid of (nu_eff, rho) starts.
    """
    k, vols = np.asarray(k, float), np.asarray(vols, float)
    atm = float(vols[np.argmin(np.abs(k))])
    if starts is None:
        starts = [np.array([atm, nu, rho]) for nu in cfg.EXP11_START_NU for rho in cfg.EXP11_START_RHO]
    lo = [cfg.EXP11_SIGMA0_BOUNDS[0], cfg.EXP11_NU_EFF_BOUNDS[0], -cfg.EXP11_RHO_BOUND]
    hi = [cfg.EXP11_SIGMA0_BOUNDS[1], cfg.EXP11_NU_EFF_BOUNDS[1], cfg.EXP11_RHO_BOUND]
    best = None
    for s in starts:
        sol = least_squares(
            _residuals, s, args=(p, k, vols), bounds=(lo, hi), x_scale=[atm, 1.0, 0.5],
            xtol=1e-12, ftol=1e-14, gtol=1e-14, max_nfev=300,
        )
        if best is None or sol.cost < best.cost:
            best = sol
    assert np.max(np.abs(best.fun)) < INVALID_RESIDUAL, "no valid fit: smile undefined at the optimum"
    sigma0, nu_eff, rho = best.x
    rms = float(np.sqrt(2.0 * best.cost / k.size))
    return PFit(float(p), float(sigma0), float(nu_eff), float(rho), rms, vols + best.fun)


def fit_all_p(k: np.ndarray, vols: np.ndarray, p_grid: tuple[float, ...] = cfg.EXP11_P_GRID) -> list[PFit]:
    """Fits of one smile for every exponent p of the grid."""
    return [fit_p_family(k, vols, p) for p in p_grid]


def closed_form_check(cases: tuple, k_grid: tuple[float, ...]) -> float:
    """Max relative difference between the p = 1 shooting distance and the closed-form SABR distance (Eq. 13)."""
    err = 0.0
    k = np.asarray(k_grid, float)
    for sigma0, nu, rho in cases:
        d = distance_to_strike_line_p_family(sigma0, k, nu, rho, 1.0)
        ref = sabr_distance(1.0, sigma0, np.exp(k), 1.0, nu, rho)
        err = max(err, float(np.max(np.abs(d / ref - 1.0))))
    return err
