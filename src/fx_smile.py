"""FX smile construction (forward delta, no premium adjustment) and SABR beta profiling.

All volatilities are in decimal units (0.1 = 10 vol points); one basis point of vol is 1e-4.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, ndtri

from src.sabr import hagan_implied_vol

BP = 1e-4
RHO_BOUND = 0.999


def strike_from_forward_delta(delta: float, sigma: float, F: float, T: float, is_call: bool) -> float:
    """Strike with the given forward delta at Black vol sigma: K = F exp(-d1 sigma sqrt(T) + sigma^2 T / 2).

    Calls have delta in (0, 1) (d1 = N^-1(delta)); puts have negative delta in (-1, 0) (d1 = N^-1(1 + delta)).
    """
    if is_call:
        assert 0.0 < delta < 1.0, "call forward delta must lie in (0, 1)"
        d1 = ndtri(delta)
    else:
        assert -1.0 < delta < 0.0, "put forward delta must lie in (-1, 0)"
        d1 = ndtri(1.0 + delta)
    return float(F * np.exp(-d1 * sigma * np.sqrt(T) + 0.5 * sigma**2 * T))


def forward_delta(K: float, sigma: float, F: float, T: float, is_call: bool) -> float:
    """Forward delta N(d1) of a call, N(d1) - 1 of a put (no premium adjustment)."""
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    return float(ndtr(d1) if is_call else ndtr(d1) - 1.0)


def atm_strike_delta_neutral(sigma_atm: float, F: float, T: float) -> float:
    """Delta-neutral straddle strike K = F exp(sigma_ATM^2 T / 2)."""
    return float(F * np.exp(0.5 * sigma_atm**2 * T))


def five_point_smile(
    atm: float, rr25: float, bf25: float, rr10: float, bf10: float, F: float, T: float
) -> tuple[np.ndarray, np.ndarray]:
    """Strikes and vols of the five-point smile, ordered (10d put, 25d put, ATM, 25d call, 10d call).

    Smile-strangle convention: wing vols are ATM + BF -/+ RR/2 (put/call), so each wing strike follows
    explicitly from its own vol.
    """
    v25p, v25c = atm + bf25 - rr25 / 2, atm + bf25 + rr25 / 2
    v10p, v10c = atm + bf10 - rr10 / 2, atm + bf10 + rr10 / 2
    vols = np.array([v10p, v25p, atm, v25c, v10c])
    strikes = np.array(
        [
            strike_from_forward_delta(-0.10, v10p, F, T, False),
            strike_from_forward_delta(-0.25, v25p, F, T, False),
            atm_strike_delta_neutral(atm, F, T),
            strike_from_forward_delta(0.25, v25c, F, T, True),
            strike_from_forward_delta(0.10, v10c, F, T, True),
        ]
    )
    return strikes, vols


def quotes_from_vol_function(
    vol_fn: Callable[[np.ndarray], np.ndarray], F: float, T: float, tol: float = 1e-14, max_iter: int = 200
) -> dict[str, float]:
    """Market quotes (atm, rr25, bf25, rr10, bf10) implied by a smile function K -> vol.

    The delta strikes depend on the vol at the strike itself, so each strike solves a fixed-point problem
    K = K(delta, vol_fn(K)), iterated until convergence.
    """

    def solve(delta: float | None, is_call: bool) -> float:
        K = F
        for _ in range(max_iter):
            sigma = float(vol_fn(np.array([K]))[0])
            K_new = (
                atm_strike_delta_neutral(sigma, F, T)
                if delta is None
                else strike_from_forward_delta(delta, sigma, F, T, is_call)
            )
            if abs(K_new / K - 1.0) < tol:
                return K_new
            K = K_new
        raise RuntimeError("delta-strike fixed point did not converge")

    vol = lambda K: float(vol_fn(np.array([K]))[0])  # noqa: E731
    atm = vol(solve(None, True))
    v25p, v25c = vol(solve(-0.25, False)), vol(solve(0.25, True))
    v10p, v10c = vol(solve(-0.10, False)), vol(solve(0.10, True))
    return {
        "atm": atm,
        "rr25": v25c - v25p,
        "bf25": 0.5 * (v25c + v25p) - atm,
        "rr10": v10c - v10p,
        "bf10": 0.5 * (v10c + v10p) - atm,
    }


def bid_ask_tolerance(
    atm_half: float, bf25_half: float, rr25_half: float, bf10_half: float, rr10_half: float
) -> np.ndarray:
    """Per-point tolerance for (10d put, 25d put, ATM, 25d call, 10d call) from half bid-ask spreads.

    ATM: its own half spread; wings combine ATM, BF and half the RR half spread in quadrature,
    sqrt(s_atm^2 + s_bf^2 + (s_rr / 2)^2).
    """
    w25 = np.sqrt(atm_half**2 + bf25_half**2 + (rr25_half / 2) ** 2)
    w10 = np.sqrt(atm_half**2 + bf10_half**2 + (rr10_half / 2) ** 2)
    return np.array([w10, w25, atm_half, w25, w10])


def _residuals(
    params: np.ndarray, beta: float, strikes: np.ndarray, vols: np.ndarray, F: float, T: float
) -> np.ndarray:
    return hagan_implied_vol(strikes, F, T, params[0], beta, params[1], params[2]) - vols


def fit_fixed_beta(
    strikes: np.ndarray, vols: np.ndarray, F: float, T: float, beta: float, starts: list[np.ndarray] | None = None
) -> tuple[np.ndarray, float]:
    """Least-squares fit of (alpha, nu, rho) at fixed beta; returns (params, unweighted RMS in vol units).

    The best of several starting points is kept (default: ATM-vol based starts with different nu, rho).
    """
    atm = float(vols[np.argmin(np.abs(np.log(strikes / F)))])
    F_pow = F ** (1.0 - beta)
    if starts is None:
        starts = [np.array([atm * F_pow, nu, rho]) for nu in (0.2, 0.6, 1.2) for rho in (-0.3, 0.3)]
    best = None
    for s in starts:
        sol = least_squares(
            _residuals,
            s,
            args=(beta, strikes, vols, F, T),
            bounds=([1e-8, 1e-8, -RHO_BOUND], [np.inf, 20.0, RHO_BOUND]),
            x_scale=[atm * F_pow, 0.5, 0.5],
            xtol=1e-14,
            ftol=1e-14,
            gtol=1e-14,
            max_nfev=2000,
        )
        if best is None or sol.cost < best.cost:
            best = sol
    return best.x, float(np.sqrt(2.0 * best.cost / strikes.size))


def fit_sabr_beta1(strikes: np.ndarray, vols: np.ndarray, F: float, T: float) -> tuple[np.ndarray, float]:
    """SABR fit at beta = 1: returns ((alpha, nu, rho), unweighted RMS)."""
    return fit_fixed_beta(strikes, vols, F, T, 1.0)


@dataclass
class BetaProfile:
    """Result of profile_beta over a beta grid."""

    beta: np.ndarray
    rms: np.ndarray
    alpha: np.ndarray
    nu: np.ndarray
    rho: np.ndarray
    nu2T: np.ndarray

    def share_within(
        self,
        tolerance: float | np.ndarray,
        strikes: np.ndarray | None = None,
        vols: np.ndarray | None = None,
        F: float | None = None,
        T: float | None = None,
    ) -> float:
        """Share of grid points whose fit is within tolerance.

        Scalar tolerance (vol units): RMS <= tolerance. Per-point tolerance array: every |residual_k| <= tol_k
        (needs strikes, vols, F, T to recompute the residuals).
        """
        if np.isscalar(tolerance):
            return float(np.mean(self.rms <= tolerance))
        ok = []
        for b, a, n, r in zip(self.beta, self.alpha, self.nu, self.rho):
            res = _residuals(np.array([a, n, r]), b, strikes, vols, F, T)
            ok.append(bool(np.all(np.abs(res) <= tolerance)))
        return float(np.mean(ok))


def profile_beta(
    strikes: np.ndarray, vols: np.ndarray, F: float, T: float, beta_grid: np.ndarray = np.linspace(0.0, 1.0, 11)
) -> BetaProfile:
    """Re-fit (alpha, nu, rho) at every beta of the grid (unweighted RMS); reports the nu^2 T diagnostic."""
    strikes, vols = np.asarray(strikes, float), np.asarray(vols, float)
    params, rms = [], []
    for b in beta_grid:
        p, e = fit_fixed_beta(strikes, vols, F, T, float(b))
        params.append(p)
        rms.append(e)
    P = np.array(params)
    return BetaProfile(np.asarray(beta_grid, float), np.array(rms), P[:, 0], P[:, 1], P[:, 2], P[:, 1] ** 2 * T)
