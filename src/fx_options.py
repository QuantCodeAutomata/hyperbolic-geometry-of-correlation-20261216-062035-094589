"""Daily FX-ETF option chains -> constant-tenor five-point smiles (ATM, 25d / 10d risk reversal and butterfly).

Pure computation, no I/O. Conventions (all vols in decimal units, T in years):

* Black on a forward F with a flat discount factor D per expiry: price = D * Black(F, K, T, vol). Both (F, D) come from
  put-call parity on near-the-money strikes, C - P = D (F - K) (an ordinary least-squares line in K), or from the
  spot with D = 1 (``forward="spot"``, r = q = 0).
* One implied vol per strike from the out-of-the-money option (put for K < F, call otherwise); the early-exercise
  premium of the American ETF options is ignored there (it is negligible for OTM, low-carry options).
* The strike smile is a vega-weighted polynomial of the vol in log-moneyness ln(K/F), evaluated only inside the
  observed strike range; the delta points use the forward delta without premium adjustment (src.fx_smile).
* Constant tenors are variance-linear interpolations of the total variance of each delta point between two expiries.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.black import black_price, black_vega, implied_vol
from src.fx_smile import atm_strike_delta_neutral, strike_from_forward_delta

MIN_PRICE = 0.05  # option closes below this price are dropped (tick noise dominates)
MIN_VOLUME = 1  # contracts traded on the day
MIN_STRIKES = 5  # strikes needed for a smile fit
MAX_POLY_DEGREE = 3  # quadratic with fewer than 8 strikes (one extra degree per three strikes)
MAX_FIT_PASSES = 2  # fit, drop strikes beyond OUTLIER_MADS robust sigmas, refit
OUTLIER_MADS = 3.5
PARITY_BAND = 0.04  # |ln(K/S)| of the strikes entering the put-call parity regression
MIN_PARITY_PAIRS = 3
DISCOUNT_RANGE = (0.8, 1.05)  # plausible fitted discount factors; outside, parity is considered broken
ETF_TICK = 0.025  # half of the 0.05 tick: price rounding noise used for the tolerance proxy
QUOTE_KEYS = ("atm", "rr25", "bf25", "rr10", "bf10")


@dataclass
class ExpirySmile:
    """Fitted smile of one expiry (ETF orientation)."""

    T: float
    F: float
    D: float
    coefficients: np.ndarray  # polynomial of ln(K/F), highest power first
    k_min: float  # observed ln(K/F) range of the strikes kept in the fit
    k_max: float
    n_strikes: int
    fit_rms: float  # unweighted RMS of the fit residuals in vol units

    def vol(self, strikes: np.ndarray) -> np.ndarray:
        """Fitted Black vol at the strikes; flat beyond the observed range (never extrapolates the polynomial)."""
        x = np.clip(np.log(np.asarray(strikes, float) / self.F), self.k_min, self.k_max)
        return np.polyval(self.coefficients, x)


def parity_forward(
    strikes: np.ndarray, call: np.ndarray, put: np.ndarray, spot: float
) -> tuple[float, float] | None:
    """Forward F and discount D from C - P = D (F - K) on strikes near the money; None if not identifiable.

    Needs MIN_PARITY_PAIRS strikes with both prices within PARITY_BAND of the spot and a discount factor inside
    DISCOUNT_RANGE.
    """
    near = np.isfinite(call) & np.isfinite(put) & (np.abs(np.log(strikes / spot)) <= PARITY_BAND)
    if near.sum() < MIN_PARITY_PAIRS:
        return None
    slope, intercept = np.polyfit(strikes[near], (call - put)[near], 1)
    D = -slope
    if not DISCOUNT_RANGE[0] <= D <= DISCOUNT_RANGE[1]:
        return None
    return float(intercept / D), float(D)


def otm_vols(
    strikes: np.ndarray, call: np.ndarray, put: np.ndarray, F: float, D: float, T: float, min_price: float = MIN_PRICE
) -> tuple[np.ndarray, np.ndarray]:
    """Strikes and implied vols from the OTM option (put below F, call at or above); NaN prices are skipped."""
    keep_k, keep_v = [], []
    for K, c, p in zip(strikes, call, put):
        is_call = K >= F
        price = c if is_call else p
        if not np.isfinite(price) or price < min_price:
            continue
        vol = implied_vol(price / D, F, K, T, is_call)
        if np.isfinite(vol):
            keep_k.append(K)
            keep_v.append(vol)
    return np.array(keep_k), np.array(keep_v)


def fit_expiry_smile(
    strikes: np.ndarray, vols: np.ndarray, F: float, D: float, T: float
) -> ExpirySmile | None:
    """Vega-weighted polynomial fit of vol against ln(K/F) with one robust outlier-rejection pass.

    Returns None if fewer than MIN_STRIKES strikes survive.
    """
    keep = np.ones(len(strikes), bool)
    for _ in range(MAX_FIT_PASSES):
        if keep.sum() < MIN_STRIKES:
            return None
        x = np.log(strikes[keep] / F)
        degree = min(MAX_POLY_DEGREE, 1 + (int(keep.sum()) - 2) // 3)
        w = black_vega(F, strikes[keep], T, vols[keep])
        coef = np.polyfit(x, vols[keep], degree, w=w / w.max())
        resid = vols - np.polyval(coef, np.log(strikes / F))
        scale = 1.4826 * np.median(np.abs(resid[keep] - np.median(resid[keep]))) + 1e-6
        new_keep = np.abs(resid) <= OUTLIER_MADS * scale
        if new_keep.sum() == keep.sum() and (new_keep == keep).all():
            break
        keep = new_keep
    if keep.sum() < MIN_STRIKES:
        return None
    x = np.log(strikes[keep] / F)
    rms = float(np.sqrt(np.mean((vols[keep] - np.polyval(coef, x)) ** 2)))
    return ExpirySmile(T, F, D, coef, float(x.min()), float(x.max()), int(keep.sum()), rms)


def smile_quotes(smile: ExpirySmile, invert: bool = False) -> dict[str, float] | None:
    """(atm, rr25, bf25, rr10, bf10) of a fitted smile; None if a 10-delta strike lies outside the observed strikes.

    ``invert=True`` returns the quotes of the reciprocal pair (S -> 1 / S): the smile is K' -> vol(1 / K') with forward
    1 / F, so an ETF call becomes a put of the reciprocal pair and the risk reversals change sign.
    """
    F, T = smile.F, smile.T
    if invert:
        vol_fn = lambda K: float(smile.vol(1.0 / K))  # noqa: E731
        F_pair = 1.0 / F
        lo, hi = F_pair * np.exp(-smile.k_max), F_pair * np.exp(-smile.k_min)
    else:
        vol_fn = lambda K: float(smile.vol(K))  # noqa: E731
        F_pair = F
        lo, hi = F * np.exp(smile.k_min), F * np.exp(smile.k_max)

    def delta_vol(delta: float | None, is_call: bool) -> float | None:
        """Vol at the strike K solving K = K(delta, vol(K)) inside the observed range, None if there is none."""
        def gap(K: float) -> float:
            sigma = vol_fn(K)
            target = (atm_strike_delta_neutral(sigma, F_pair, T) if delta is None
                      else strike_from_forward_delta(delta, sigma, F_pair, T, is_call))
            return np.log(target / K)
        if gap(lo) * gap(hi) > 0:
            return None
        return vol_fn(brentq(gap, lo, hi, xtol=1e-12 * F_pair))

    vols = [delta_vol(*point) for point in ((-0.10, False), (-0.25, False), (None, True), (0.25, True), (0.10, True))]
    if any(v is None for v in vols):
        return None
    return quotes_from_delta_vols(np.array(vols))


def delta_point_vols(quotes: dict[str, float]) -> np.ndarray:
    """Vols of (10d put, 25d put, ATM, 25d call, 10d call) from the five quotes."""
    atm = quotes["atm"]
    return np.array([
        atm + quotes["bf10"] - quotes["rr10"] / 2,
        atm + quotes["bf25"] - quotes["rr25"] / 2,
        atm,
        atm + quotes["bf25"] + quotes["rr25"] / 2,
        atm + quotes["bf10"] + quotes["rr10"] / 2,
    ])


def quotes_from_delta_vols(vols: np.ndarray) -> dict[str, float]:
    """Inverse of delta_point_vols."""
    v10p, v25p, atm, v25c, v10c = vols
    return {
        "atm": atm,
        "rr25": v25c - v25p,
        "bf25": 0.5 * (v25c + v25p) - atm,
        "rr10": v10c - v10p,
        "bf10": 0.5 * (v10c + v10p) - atm,
    }


def interpolate_tenor(
    T: float, T1: float, quotes1: dict[str, float], T2: float, quotes2: dict[str, float]
) -> dict[str, float]:
    """Quotes at maturity T in [T1, T2], total variance of every delta point linear in T."""
    assert T1 <= T <= T2 and T1 < T2, "tenor must be bracketed by the two expiries"
    w = (T - T1) / (T2 - T1)
    var = (1 - w) * delta_point_vols(quotes1) ** 2 * T1 + w * delta_point_vols(quotes2) ** 2 * T2
    return quotes_from_delta_vols(np.sqrt(var / T))


def bracket_expiries(
    T_target: float, maturities: np.ndarray, min_T: float, max_ratio: float
) -> tuple[int, int] | None:
    """Indices of the nearest expiries below and above T_target (both >= min_T, T_hi / T_lo <= max_ratio)."""
    ok = np.flatnonzero(maturities >= min_T)
    lower = ok[maturities[ok] <= T_target]
    upper = ok[maturities[ok] >= T_target]
    if lower.size == 0 or upper.size == 0:
        return None
    lo, hi = lower[np.argmax(maturities[lower])], upper[np.argmin(maturities[upper])]
    if maturities[hi] / maturities[lo] > max_ratio:
        return None
    return int(lo), int(hi)


def atm_tick_vol(smile: ExpirySmile) -> float:
    """Vol-equivalent of half a price tick at the ATM strike: the rounding noise of an option close."""
    vega = float(black_vega(smile.F, smile.F, smile.T, smile.vol(np.array([smile.F]))[0])) * smile.D
    return ETF_TICK / vega


def black_chain(
    strikes: np.ndarray, vol_fn, F: float, T: float, D: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Call and put prices D * Black(F, K, T, vol_fn(K)) for a strike grid (synthetic chains for tests)."""
    vols = vol_fn(strikes)
    return D * black_price(F, strikes, T, vols, True), D * black_price(F, strikes, T, vols, False)


MIN_EXPIRY_DAYS = 7  # expiries closer than this are not used (pin risk, no time value)
MAX_EXPIRY_RATIO = 3.0  # maximal T_upper / T_lower of the two expiries bracketing a tenor
TENOR_YEARS = {"1M": 1 / 12, "3M": 0.25, "6M": 0.5, "1Y": 1.0}
DAYS_PER_YEAR = 365.0
FORWARD_MODES = ("parity", "spot", "auto")


def expiry_smiles(
    chain: pd.DataFrame, spot: float, date: pd.Timestamp, forward: str = "auto", min_volume: int = MIN_VOLUME
) -> dict[pd.Timestamp, ExpirySmile]:
    """Fitted smile of every expiry of one day's chain (columns expiry, strike, is_call, close, volume).

    ``forward``: "parity" (expiry dropped if parity is not identifiable), "spot" (F = spot, D = 1) or "auto"
    (parity when identifiable, spot otherwise).
    """
    assert forward in FORWARD_MODES, forward
    out = {}
    chain = chain[chain["volume"] >= min_volume]
    for expiry, group in chain.groupby("expiry"):
        T = (expiry - date).days / DAYS_PER_YEAR
        if T < MIN_EXPIRY_DAYS / DAYS_PER_YEAR:
            continue
        table = group.pivot_table(index="strike", columns="is_call", values="close", aggfunc="last")
        strikes = table.index.to_numpy(float)
        call = table[True].to_numpy(float) if True in table else np.full(len(strikes), np.nan)
        put = table[False].to_numpy(float) if False in table else np.full(len(strikes), np.nan)
        pair = None if forward == "spot" else parity_forward(strikes, call, put, spot)
        if pair is None:
            if forward == "parity":
                continue
            pair = (spot, 1.0)
        K, vols = otm_vols(strikes, call, put, *pair, T)
        smile = fit_expiry_smile(K, vols, *pair, T) if len(K) else None
        if smile is not None:
            out[expiry] = smile
    return out


def tenor_quotes(smiles: dict[pd.Timestamp, ExpirySmile], tenor_years: float, invert: bool) -> dict[str, float] | None:
    """Constant-tenor quotes (and diagnostics) from the expiry smiles, None if the tenor cannot be bracketed.

    Expiries whose smile has a 10-delta strike outside the observed strikes are not eligible.
    """
    candidates = []
    for smile in smiles.values():
        quotes = smile_quotes(smile, invert)
        if quotes is not None:
            candidates.append((smile, quotes))
    if not candidates:
        return None
    T = np.array([s.T for s, _ in candidates])
    pair = bracket_expiries(tenor_years, T, MIN_EXPIRY_DAYS / DAYS_PER_YEAR, MAX_EXPIRY_RATIO)
    if pair is None:
        return None
    (s1, q1), (s2, q2) = candidates[pair[0]], candidates[pair[1]]
    if s1.T == s2.T:
        quotes, w = q1, 0.0
    else:
        quotes, w = interpolate_tenor(tenor_years, s1.T, q1, s2.T, q2), (tenor_years - s1.T) / (s2.T - s1.T)
    return {
        **quotes,
        "T_lower": s1.T, "T_upper": s2.T,
        "n_strikes_used": min(s1.n_strikes, s2.n_strikes),
        "fit_rms": max(s1.fit_rms, s2.fit_rms),
        "tick_vol": max(atm_tick_vol(s1), atm_tick_vol(s2)),
        "F_etf": (1 - w) * s1.F + w * s2.F,
        "D": (1 - w) * s1.D + w * s2.D,
    }
