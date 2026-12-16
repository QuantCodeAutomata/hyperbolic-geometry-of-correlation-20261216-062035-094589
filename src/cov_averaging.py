"""Out-of-sample covariance-averaging protocol (paper Sec. 5, Table 10, Fig. 5).

At each rebalancing date the past n*w daily returns form n non-overlapping w-day windows; their
sample covariances are averaged by one of six schemes, the unconstrained minimum-variance
portfolio of the averaged matrix is formed, and its reported risk sqrt(w'S_bar w) is compared with
the risk realised over the next h days. Windows end at the rebalancing date and the evaluation
window starts the day after, so no future return enters an estimate.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from src import spd

SCHEMES = ("euclid", "bures", "logeuclid", "karcher", "karcher_corrected", "ledoit_wolf")


def returns_from_ohlcv(bars: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns (rows = dates, columns = tickers) from long-format OHLCV bars."""
    close = bars.pivot(index="date", columns="ticker", values="close").sort_index()
    return np.log(close).diff().dropna()


def month_end_positions(dates: pd.Index) -> np.ndarray:
    """Positions of the last trading day of each calendar month in a sorted date index."""
    idx = pd.DatetimeIndex(dates)
    month = idx.year * 12 + idx.month
    return np.flatnonzero(np.r_[month[1:] != month[:-1], True])


def rebalance_positions(dates: pd.Index, history: int, horizon: int) -> np.ndarray:
    """Month-end positions with `history` returns before (inclusive) and `horizon` returns after."""
    pos = month_end_positions(dates)
    return pos[(pos >= history - 1) & (pos + horizon < len(dates))]


def window_covariances(past: np.ndarray, n: int, w: int) -> np.ndarray:
    """(n, p, p) sample covariances (ddof=1, per-window demeaning) of n consecutive w-day windows."""
    assert past.shape[0] == n * w, "past must hold exactly n*w returns"
    X = past.reshape(n, w, -1)
    X = X - X.mean(axis=1, keepdims=True)
    return np.einsum("nti,ntj->nij", X, X) / (w - 1)


def ledoit_wolf_constant_correlation(X: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2004, 'Honey, I shrunk the sample covariance matrix') shrinkage towards the
    constant-correlation target; custom implementation (sklearn only offers the scaled-identity target).

    With demeaned X (N x p), s_ij = (1/N) sum_t x_ti x_tj, r_ij = s_ij/sqrt(s_ii s_jj), rbar the mean
    off-diagonal correlation, target F with f_ii = s_ii and f_ij = rbar sqrt(s_ii s_jj):
        pi_ij    = (1/N) sum_t (x_ti x_tj - s_ij)^2,                pi    = sum_ij pi_ij
        rho      = sum_i pi_ii + sum_{i != j} (rbar/2) [ sqrt(s_jj/s_ii) theta_{ii,ij} + sqrt(s_ii/s_jj) theta_{jj,ij} ]
        theta_{kk,ij} = (1/N) sum_t (x_tk^2 - s_kk)(x_ti x_tj - s_ij),  gamma = ||F - S||_F^2
        kappa    = (pi - rho)/gamma,   delta = clip(kappa/N, 0, 1),   Sigma = delta F + (1-delta) S.
    The result is rescaled by N/(N-1) to the ddof=1 convention used for the window covariances.
    """
    N, p = X.shape
    X = X - X.mean(axis=0)
    S = X.T @ X / N
    sd = np.sqrt(np.diag(S))
    corr = S / np.outer(sd, sd)
    rbar = (corr.sum() - p) / (p * (p - 1))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, np.diag(S))

    Y = np.einsum("ti,tj->tij", X, X)
    pi_mat = ((Y - S) ** 2).mean(axis=0)
    theta = np.einsum("tk,tij->kij", X**2 - np.diag(S), Y - S) / N
    I, J = np.indices((p, p))
    ratio = sd[J] / sd[I]  # sqrt(s_jj / s_ii)
    off = (rbar / 2.0) * (ratio * theta[I, I, J] + theta[J, I, J] / ratio)
    np.fill_diagonal(off, 0.0)
    pi_hat = pi_mat.sum()
    rho_hat = np.trace(pi_mat) + off.sum()
    gamma_hat = ((F - S) ** 2).sum()
    delta = float(np.clip((pi_hat - rho_hat) / gamma_hat / N, 0.0, 1.0))
    return (delta * F + (1.0 - delta) * S) * N / (N - 1)


def average_covariances(past: np.ndarray, n: int, w: int) -> dict[str, np.ndarray]:
    """Averaged covariance matrix of every scheme in SCHEMES for one rebalancing date.

    karcher_corrected multiplies the Karcher mean by exp(-b), b = spd.wishart_log_shift(w-1, p): a
    window covariance of w returns has w-1 Wishart degrees of freedom (ddof=1). ledoit_wolf shrinks
    the pooled sample of the n windows (one covariance of all n*w returns)."""
    covs = window_covariances(past, n, w)
    karcher = spd.karcher_mean(covs)
    b = spd.wishart_log_shift(w - 1, covs.shape[-1])
    return {
        "euclid": spd.euclidean_mean(covs),
        "bures": spd.bures_wasserstein_mean(covs),
        "logeuclid": spd.log_euclidean_mean(covs),
        "karcher": karcher,
        "karcher_corrected": karcher * np.exp(-b),
        "ledoit_wolf": ledoit_wolf_constant_correlation(past),
    }


def evaluate_portfolio(S_bar: np.ndarray, future: np.ndarray) -> tuple[float, float]:
    """(reported, realised) risk of the minimum-variance portfolio of S_bar.

    Realised risk is sqrt(w'S_hat w) with S_hat the mean-zero second-moment matrix of the h future
    daily returns, i.e. the root mean square of the daily portfolio returns."""
    w = spd.min_variance_weights(S_bar)
    return float(spd.portfolio_risk(w, S_bar)), float(np.sqrt(np.mean((future @ w) ** 2)))


def run_protocol(returns: np.ndarray, dates: pd.Index, w: int, n: int, h: int) -> dict[str, np.ndarray]:
    """Reported and realised risks of all schemes at every rebalancing date.

    Returns {"reported": (R, 6), "realised": (R, 6), "positions": (R,)} with columns in SCHEMES order."""
    positions = rebalance_positions(dates, n * w, h)
    reported = np.empty((len(positions), len(SCHEMES)))
    realised = np.empty_like(reported)
    for k, t in enumerate(positions):
        past = returns[t - n * w + 1:t + 1]
        future = returns[t + 1:t + 1 + h]
        assert past.shape[0] == n * w and future.shape[0] == h
        for j, S_bar in enumerate(average_covariances(past, n, w).values()):
            reported[k, j], realised[k, j] = evaluate_portfolio(S_bar, future)
    return {"reported": reported, "realised": realised, "positions": positions}


def underreport(log_ratio: np.ndarray) -> np.ndarray:
    """Under-report exp(mean(log(realised/reported))) - 1 over rebalancing dates (axis 0); positive
    means the reported risk is below the realised risk."""
    return np.exp(np.mean(log_ratio, axis=0)) - 1.0


def moving_block_indices(n_obs: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_obs) index matrix of the moving-block bootstrap (overlapping blocks of length block)."""
    n_blocks = -(-n_obs // block)
    starts = rng.integers(0, n_obs - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)
    return idx[:, :n_obs]


def block_bootstrap_interval(
    log_ratio: np.ndarray, block: int, n_boot: int, rng: np.random.Generator, level: float = 0.95,
    stat: Callable[[np.ndarray], np.ndarray] = underreport,
) -> tuple[float, float, float]:
    """(lower, point, upper) percentile interval of stat over rebalancing dates, moving-block bootstrap."""
    idx = moving_block_indices(len(log_ratio), block, n_boot, rng)
    draws = np.array([stat(log_ratio[i]) for i in idx])
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(draws, [alpha, 1.0 - alpha])
    return float(lo), float(stat(log_ratio)), float(hi)


def gaussian_control_returns(returns: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Multivariate-normal returns of the same shape with the full-sample covariance (zero mean)
    held constant, so that any under-report is pure estimation noise."""
    cov = np.cov(returns, rowvar=False)
    return rng.multivariate_normal(np.zeros(cov.shape[0]), cov, size=returns.shape[0], method="cholesky")


def wishart_shift_simulated(dof: int, p: int, n_sim: int, rng: np.random.Generator, chunk: int = 20000) -> float:
    """Monte-Carlo b = mean(log det(W/dof))/p for W = X X', X ~ N(0,1)^{p x dof} (E logm(W/dof) = b I)."""
    total, done = 0.0, 0
    while done < n_sim:
        m = min(chunk, n_sim - done)
        X = rng.standard_normal((m, p, dof))
        total += np.linalg.slogdet(X @ X.transpose(0, 2, 1) / dof)[1].sum()
        done += m
    return float(total / n_sim / p)
