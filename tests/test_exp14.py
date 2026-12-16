"""Tests of the out-of-sample covariance averaging protocol (paper Sec. 5, Table 10)."""

import numpy as np
import pandas as pd
import pytest

from exp import exp14_oos_covariance_averaging as e14
from src import config, cov_averaging as ca, spd


def regime_returns(n_days: int = 900, p: int = 4, seed: int = 0) -> pd.DataFrame:
    """Gaussian returns alternating between a calm (corr 0.2) and a crisis (corr 0.8, 2.5x vol) regime."""
    rng = np.random.default_rng(seed)
    corr = lambda r: r * np.ones((p, p)) + (1 - r) * np.eye(p)
    calm, crisis = 0.008 * corr(0.2), 0.02 * corr(0.8)
    regime = (np.arange(n_days) // 63) % 3 == 2
    x = np.where(regime[:, None], rng.multivariate_normal(np.zeros(p), crisis, n_days), rng.multivariate_normal(np.zeros(p), calm, n_days))
    return pd.DataFrame(x, index=pd.bdate_range("2015-01-01", periods=n_days), columns=list("ABCDEFGH")[:p])


def test_month_end_and_rebalance_positions() -> None:
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    pos = ca.month_end_positions(dates)
    assert len(pos) == 12
    assert all(dates[i].month != dates[i + 1].month for i in pos[:-1])
    reb = ca.rebalance_positions(dates, 100, 21)
    assert reb.min() >= 99 and reb.max() + 21 < len(dates)


def test_window_covariances_non_overlapping_and_ddof() -> None:
    x = np.random.default_rng(1).normal(size=(60, 3))
    covs = ca.window_covariances(x, 3, 20)
    assert np.allclose(covs[1], np.cov(x[20:40], rowvar=False))
    with pytest.raises(AssertionError):
        ca.window_covariances(x[:50], 3, 20)


def test_all_schemes_spd_and_determinant_properties() -> None:
    returns = regime_returns().to_numpy()
    avg = ca.average_covariances(returns[:252], 12, 21)
    assert list(avg) == list(ca.SCHEMES)
    covs = ca.window_covariances(returns[:252], 12, 21)
    log_dets = np.linalg.slogdet(covs)[1]
    for name, S in avg.items():
        assert np.allclose(S, S.T) and np.linalg.eigvalsh(S).min() > 0, name
    assert np.isclose(np.linalg.slogdet(avg["karcher"])[1], log_dets.mean())
    assert np.isclose(np.linalg.slogdet(avg["logeuclid"])[1], log_dets.mean())
    assert np.linalg.slogdet(avg["euclid"])[1] > log_dets.mean()
    b = spd.wishart_log_shift(20, 4)
    assert np.allclose(avg["karcher_corrected"], avg["karcher"] * np.exp(-b))
    assert np.linalg.slogdet(avg["bures"])[1] > log_dets.mean() - 1e-9 and np.linalg.slogdet(avg["bures"])[1] < np.linalg.slogdet(avg["euclid"])[1]


def test_ledoit_wolf_constant_correlation_properties() -> None:
    x = np.random.default_rng(2).multivariate_normal(np.zeros(5), 0.01 * (0.5 * np.ones((5, 5)) + 0.5 * np.eye(5)), size=60)
    S = ca.ledoit_wolf_constant_correlation(x)
    sample = np.cov(x, rowvar=False)
    assert np.linalg.eigvalsh(S).min() > 0 and np.allclose(S, S.T)
    assert np.linalg.cond(S) <= np.linalg.cond(sample) + 1e-9  # shrinkage improves conditioning
    sd = np.sqrt(np.diag(S))
    assert np.allclose(sd, np.sqrt(np.diag(sample)), rtol=0.2)
    long = np.random.default_rng(3).multivariate_normal(np.zeros(5), np.eye(5), size=200000)
    assert np.allclose(ca.ledoit_wolf_constant_correlation(long), np.cov(long, rowvar=False), atol=1e-2)  # delta -> 0


def test_no_look_ahead() -> None:
    """Windows end at the rebalancing date; the evaluation window starts strictly after it."""
    base = regime_returns(500)
    values = base.to_numpy()
    res = ca.run_protocol(values, base.index, 21, 4, 21)
    t = res["positions"][3]
    modified = values.copy()
    modified[t + 22:] += 1.0  # beyond the evaluation window
    res2 = ca.run_protocol(modified, base.index, 21, 4, 21)
    assert np.allclose(res["reported"][:4], res2["reported"][:4]) and np.allclose(res["realised"][:4], res2["realised"][:4])
    modified = values.copy()
    modified[t + 1:t + 22] *= 3.0  # the evaluation window changes realised but never reported risk
    res3 = ca.run_protocol(modified, base.index, 21, 4, 21)
    assert np.allclose(res["reported"][3], res3["reported"][3]) and not np.allclose(res["realised"][3], res3["realised"][3])
    assert res["positions"][0] >= 4 * 21 - 1


def test_regime_data_gives_positive_geodesic_underreport_and_euclid_near_zero() -> None:
    returns = regime_returns(1500)
    res = ca.run_protocol(returns.to_numpy(), returns.index, 21, 12, 21)
    row = e14.table_row(res)
    assert row["karcher"] > row["euclid"] + 5 and row["karcher"] > row["karcher_corrected"] and row["logeuclid"] > row["euclid"] + 5
    assert abs(row["euclid"]) < 15


def test_constant_covariance_underreport_is_wishart_noise_and_correction_removes_it() -> None:
    rng = np.random.default_rng(4)
    p, w, n = 4, 21, 12
    x = rng.standard_normal((6000, p)) * 0.01
    idx = pd.bdate_range("2000-01-03", periods=len(x))
    res = ca.run_protocol(x, idx, w, n, 21)
    row = e14.table_row(res)
    assert row["karcher"] > 0 and row["karcher_corrected"] < row["karcher"]


def test_wishart_shift_matches_paper() -> None:
    sim = ca.wishart_shift_simulated(20, 10, 100000, np.random.default_rng(5))
    assert abs(sim - spd.wishart_log_shift(20, 10)) < 3e-3
    assert np.isclose(spd.wishart_log_shift(20, 10), -0.3411, atol=2e-4)


def test_bootstrap_sanity() -> None:
    rng = np.random.default_rng(6)
    idx = ca.moving_block_indices(100, 6, 50, rng)
    assert idx.shape == (50, 100) and idx.min() >= 0 and idx.max() < 100
    assert np.all(np.diff(idx[:, :6], axis=1) == 1)  # contiguous blocks
    x = np.log(1.2) + 0.05 * rng.standard_normal(200)
    lo, pt, hi = ca.block_bootstrap_interval(x, 6, 1000, rng)
    assert lo < pt < hi and np.isclose(pt, 0.2, atol=0.02)
    z = 0.1 * rng.standard_normal(200)
    lo, _, hi = ca.block_bootstrap_interval(z, 6, 1000, rng)
    assert lo < 0 < hi


def test_gaussian_control_matches_full_sample_covariance() -> None:
    returns = regime_returns(900).to_numpy()
    sim = ca.gaussian_control_returns(np.vstack([returns] * 20), np.random.default_rng(7))
    assert np.allclose(np.cov(sim, rowvar=False), np.cov(np.vstack([returns] * 20), rowvar=False), rtol=0.1, atol=2e-5)


def test_exp14_analyse_smoke() -> None:
    returns = regime_returns(700)
    out = e14.analyse(returns, [(21, 6, 21), (63, 4, 63)], 50, 1, 0)
    assert set(out["table10"]) == {"21x6", "63x4"} and set(out["control"]) == {"21x6", "63x4"}
    assert set(e14.decomposition(out)["21x6"]) == {"observed", "noise", "regime"}


@pytest.mark.market_data
def test_market_data_slice(etf_returns_slice: pd.DataFrame) -> None:
    r = etf_returns_slice
    assert 400 < len(r) < 600 and r.shape[1] == 4 and np.isfinite(r.to_numpy()).all()
    res = ca.run_protocol(r.to_numpy(), r.index, 21, 6, 21)
    assert len(res["positions"]) >= 10 and np.all(res["realised"] > 0) and np.all(res["reported"] > 0)
    assert config.EXP14_CONFIGS[0] == (21, 12, 21)
