"""Tests of the skew maturity-structure fits (paper Sec. 9.4)."""

import mpmath as mp
import numpy as np
import pandas as pd
import pytest
import sympy as sp

from src import config as cfg
from src.curvature import NU, gauss_curvature
from src.fx_smile import quotes_from_vol_function
from src.sabr import hagan_implied_vol
from src.skew_term_structure import (
    aligned_days,
    compare_families,
    fit_lambda_sabr,
    fit_power_law,
    fit_smile_row,
    h_function,
    lambda_sabr_metric,
    lambda_sabr_sde,
    lambda_sabr_skew,
    power_law_skew,
    same_sign,
    skew_panel,
    synthetic_skews,
)

T3 = np.array(cfg.EXP13_SYNTH_T)


def test_h_limits_and_monotonicity() -> None:
    assert h_function(0.0) == 1.0
    assert abs(h_function(1e-9) - 1.0) < 1e-9
    z = np.array([1e3, 1e5, 1e7])
    assert np.allclose(h_function(z) * z / 2, 1.0, rtol=2e-3)
    grid = np.logspace(-6, 4, 2000)
    assert np.all(np.diff(h_function(grid)) < 0)
    assert np.all((h_function(grid) > 0) & (h_function(grid) <= 1))


def test_h_matches_high_precision_across_series_switch() -> None:
    mp.mp.dps = 50
    for z in (1e-6, 0.01, 0.3, 0.4999, 0.5, 0.5001, 1.0, 7.0):
        ref = 2 * (mp.mpf(z) - 1 + mp.exp(-mp.mpf(z))) / mp.mpf(z) ** 2
        assert abs(h_function(z) / float(ref) - 1) < 1e-13


def test_drift_does_not_enter_metric() -> None:
    drift, diffusion, _ = lambda_sabr_sde()
    assert any(s.name == "lambda" for s in drift.free_symbols)
    g = lambda_sabr_metric()
    assert not any(s.name in ("lambda", "theta") for s in g.free_symbols)
    assert sp.simplify(g - diffusion.inv()) == sp.zeros(2, 2)


def test_metric_is_hyperbolic_constant_curvature_independent_of_lambda() -> None:
    _, _, coords = lambda_sabr_sde()
    k = gauss_curvature(lambda_sabr_metric(), coords)
    assert sp.simplify(k + NU**2) == 0


def test_power_law_recovered_exactly_and_wins() -> None:
    rng = np.random.default_rng(3)
    skews, truth = synthetic_skews("power", 30, tuple(T3), rng)
    res = compare_families(np.tile(T3, (30, 1)), skews)
    assert np.allclose(res.gamma, truth.gamma, atol=1e-12)
    assert np.allclose(res.c, truth.c, rtol=1e-12)
    assert res.rmse_power.max() < 1e-12
    assert res.power_wins.all()


def test_lambda_sabr_recovered_exactly_and_wins() -> None:
    rng = np.random.default_rng(4)
    skews, truth = synthetic_skews("lambda", 30, tuple(T3), rng)
    res = compare_families(np.tile(T3, (30, 1)), skews)
    assert np.allclose(res.lam, truth.lam, rtol=1e-6)
    assert np.allclose(res.a, truth.a, rtol=1e-6)
    assert res.rmse_lambda.max() < 1e-7
    assert not res.power_wins.any()
    assert not res.lam_at_bound.any()


def test_positive_skews_keep_sign_and_log_rmse_is_scale_free() -> None:
    S = power_law_skew(T3, 0.1, 0.3)
    p, q = fit_power_law(T3, S), fit_lambda_sabr(T3, lambda_sabr_skew(T3, 0.2, 2.0))
    assert p.c > 0 and q.a > 0 and abs(p.gamma - 0.3) < 1e-12
    noisy = S * np.array([1.05, 0.97, 1.02])
    assert abs(fit_power_law(T3, 7.0 * noisy).rmse - fit_power_law(T3, noisy).rmse) < 1e-12
    assert abs(fit_lambda_sabr(T3, 7.0 * noisy).rmse - fit_lambda_sabr(T3, noisy).rmse) < 1e-8


def test_lambda_sabr_cannot_follow_steep_decay() -> None:
    S = power_law_skew(T3, 0.1, 1.5)
    q, p = fit_lambda_sabr(T3, S), fit_power_law(T3, S)
    assert p.rmse < 1e-12 < q.rmse
    assert q.at_bound and q.lam == pytest.approx(cfg.EXP13_LAMBDA_BOUNDS[1])


def test_same_sign_mask() -> None:
    s = np.array([[-1.0, -2.0, -3.0], [1.0, 2.0, 3.0], [-1.0, 2.0, 3.0], [0.0, 1.0, 1.0]])
    assert same_sign(s).tolist() == [True, True, False, False]


def smile_rows(pair: str, date: str, tenors: dict[str, float], alpha: float, nu: float, rho: float, F: float = 1.1) -> list[dict]:
    rows = []
    for tenor, T in tenors.items():
        quotes = quotes_from_vol_function(lambda K: hagan_implied_vol(K, F, T, alpha, 1.0, nu, rho), F, T)
        rows.append({"date": pd.Timestamp(date), "pair": pair, "tenor": tenor, "F": F, "T": T, **quotes})
    return rows


def test_sabr_row_fit_recovers_parameters_and_skew() -> None:
    row = pd.Series(smile_rows("EURUSD", "2020-01-02", {"3M": 0.25}, 0.08, 0.9, -0.4)[0])
    fit = fit_smile_row(row)
    assert abs(fit["nu"] - 0.9) < 1e-3 and abs(fit["rho"] + 0.4) < 1e-3
    assert abs(fit["skew"] - (-0.4 * 0.9 / 2)) < 1e-3
    assert fit["rms_bp"] < 0.1


def test_alignment_and_panel_on_partial_days() -> None:
    tenors = {"1M": 1 / 12, "3M": 0.25, "6M": 0.5}
    rows = smile_rows("EURUSD", "2020-01-02", tenors, 0.08, 0.9, -0.4) + smile_rows("EURUSD", "2020-01-03", {"1M": 1 / 12, "3M": 0.25}, 0.08, 0.9, -0.4)
    smiles = pd.DataFrame(rows)
    al = aligned_days(smiles, ("1M", "3M", "6M"))
    assert len(al) == 3 and (al["date"] == pd.Timestamp("2020-01-02")).all()
    fits = al.assign(skew=-0.18, rms_bp=1.0)
    panel = skew_panel(fits, ("1M", "3M", "6M"))
    assert len(panel) == 1 and panel.loc[0, "T_6M"] == 0.5 and panel.loc[0, "skew_1M"] == -0.18
