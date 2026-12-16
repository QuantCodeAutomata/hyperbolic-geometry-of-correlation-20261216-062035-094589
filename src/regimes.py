"""Two-regime (calm / crisis) covariance model shared by the SPD experiments (paper Secs. 3-4).

Regime covariances are Sigma = D R D with an equicorrelation matrix R and a diagonal D of daily
volatilities (annual volatility / sqrt(trading days per year)).
"""

import numpy as np

from src import spd

TRADING_DAYS = 252


def equicorrelation(p: int, rho: float) -> np.ndarray:
    """p x p equicorrelation matrix with off-diagonal rho."""
    return (1.0 - rho) * np.eye(p) + rho * np.ones((p, p))


def vol_vector(p: int, base_vol: float, dispersion: float) -> np.ndarray:
    """Annual volatilities base_vol * linspace(1-dispersion, 1+dispersion, 5)[:p]; the p assets are
    the first p of a fixed five-asset set so that 2- and 5-asset settings share their first assets."""
    multipliers = np.linspace(1.0 - dispersion, 1.0 + dispersion, 5)
    return base_vol * multipliers[:p]


def regime_covariance(p: int, base_vol: float, dispersion: float, rho: float) -> np.ndarray:
    """Daily covariance matrix of one regime."""
    d = vol_vector(p, base_vol, dispersion) / np.sqrt(TRADING_DAYS)
    return d[:, None] * equicorrelation(p, rho) * d[None, :]


def crisis_indicator(length: int, start: int, duration: int) -> np.ndarray:
    """Boolean daily regime sequence: crisis on [start, start+duration), calm elsewhere."""
    seq = np.zeros(length, dtype=bool)
    seq[start:start + duration] = True
    assert seq.any() and not seq.all(), "regime sequence must contain both regimes"
    return seq


def window_crisis_shares(seq: np.ndarray, window: int, stride: int, n_windows: int) -> np.ndarray:
    """Fraction of crisis days in each of n_windows overlapping windows (first window at day 0)."""
    starts = stride * np.arange(n_windows)
    assert starts[-1] + window <= len(seq), "regime sequence too short for the windows"
    return np.array([seq[s:s + window].mean() for s in starts])


def mixture_covariances(shares: np.ndarray, calm: np.ndarray, crisis: np.ndarray) -> np.ndarray:
    """Arithmetic mixture (1-q) calm + q crisis for each share q (zero-mean regimes)."""
    q = np.asarray(shares, float)[:, None, None]
    return (1.0 - q) * calm + q * crisis


def determinant_swelling(Ss: np.ndarray) -> float:
    """det(Euclidean mean) / geometric mean of the per-matrix determinants."""
    log_dets = np.linalg.slogdet(Ss)[1]
    return float(np.exp(np.linalg.slogdet(spd.euclidean_mean(Ss))[1] - log_dets.mean()))
