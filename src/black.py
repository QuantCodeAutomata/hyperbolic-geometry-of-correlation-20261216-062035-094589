"""Black (1976) forward-measure call/put prices, vega and implied volatility."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def black_price(F: np.ndarray | float, K: np.ndarray | float, T: float,
                vol: np.ndarray | float, is_call: bool = True) -> np.ndarray:
    """Undiscounted Black price of a European option on forward F (vol, K may be arrays)."""
    F, K, vol = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float), np.asarray(vol, float))
    sd = vol * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    call = F * ndtr(d1) - K * ndtr(d2)
    call = np.where(sd > 0, call, np.maximum(F - K, 0.0))
    return call if is_call else call - (F - K)


def black_vega(F: np.ndarray | float, K: np.ndarray | float, T: float,
               vol: np.ndarray | float) -> np.ndarray:
    """Undiscounted Black vega dC/dvol = F*phi(d1)*sqrt(T)."""
    F, K, vol = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float), np.asarray(vol, float))
    sd = vol * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    return F * np.exp(-0.5 * d1**2) / _SQRT_2PI * np.sqrt(T)


def implied_vol(price: float, F: float, K: float, T: float, is_call: bool = True,
                lo: float = 1e-6, hi: float = 10.0) -> float:
    """Black implied volatility by Brent root finding; NaN if the price is outside the no-arbitrage band."""
    intrinsic = max(F - K, 0.0) if is_call else max(K - F, 0.0)
    if not np.isfinite(price) or price <= intrinsic + 1e-14:
        return float("nan")
    f = lambda v: float(black_price(F, K, T, v, is_call)) - price
    if f(lo) > 0 or f(hi) < 0:
        return float("nan")
    return brentq(f, lo, hi, xtol=1e-14, rtol=1e-13, maxiter=200)


def implied_vol_otm(price_call: float, F: float, K: float, T: float) -> float:
    """Implied vol from a call price, inverting through the OTM option (put if K<F) for accuracy."""
    if K >= F:
        return implied_vol(price_call, F, K, T, True)
    return implied_vol(price_call - (F - K), F, K, T, False)
