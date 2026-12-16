"""Tests for src/fx_smile.py (forward-delta strikes, five-point smile, beta profiling) and exp 10 (synthetic)."""

import numpy as np
import pytest
from scipy.special import ndtr

from exp import exp10_fx_sabr_profiling as e10
from src import config as cfg
from src.fx_smile import (
    atm_strike_delta_neutral,
    bid_ask_tolerance,
    fit_sabr_beta1,
    five_point_smile,
    forward_delta,
    profile_beta,
    quotes_from_vol_function,
    strike_from_forward_delta,
)
from src.sabr import hagan_implied_vol


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("delta", [0.1, 0.25, 0.5, 0.75])
def test_delta_strike_roundtrip(delta, is_call):
    d = delta if is_call else -delta
    K = strike_from_forward_delta(d, 0.12, 1.1, 0.75, is_call)
    assert forward_delta(K, 0.12, 1.1, 0.75, is_call) == pytest.approx(d, abs=1e-13)


def test_strike_ordering_and_put_call_parity_of_delta():
    Kc = strike_from_forward_delta(0.25, 0.1, 1.0, 1.0, True)
    Kp = strike_from_forward_delta(-0.25, 0.1, 1.0, 1.0, False)
    assert Kp < 1.0 < Kc
    assert forward_delta(Kc, 0.1, 1.0, 1.0, True) - forward_delta(Kc, 0.1, 1.0, 1.0, False) == pytest.approx(1.0)


def test_closed_form_strike_formula():
    sigma, F, T = 0.2, 100.0, 2.0
    K = strike_from_forward_delta(0.25, sigma, F, T, True)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    assert ndtr(d1) == pytest.approx(0.25, abs=1e-14)


def test_atm_delta_neutral_straddle_has_zero_net_delta():
    sigma, F, T = 0.15, 1.2, 0.5
    K = atm_strike_delta_neutral(sigma, F, T)
    assert forward_delta(K, sigma, F, T, True) + forward_delta(K, sigma, F, T, False) == pytest.approx(0.0, abs=1e-14)


def test_delta_sign_conventions_are_enforced():
    with pytest.raises(AssertionError):
        strike_from_forward_delta(0.25, 0.1, 1.0, 1.0, False)
    with pytest.raises(AssertionError):
        strike_from_forward_delta(-0.25, 0.1, 1.0, 1.0, True)


def test_five_point_smile_wing_vols_and_order():
    strikes, vols = five_point_smile(0.10, -0.01, 0.003, -0.025, 0.009, 1.1, 1.0)
    assert np.all(np.diff(strikes) > 0)
    assert vols == pytest.approx(
        [0.10 + 0.009 + 0.0125, 0.10 + 0.003 + 0.005, 0.10, 0.10 + 0.003 - 0.005, 0.10 + 0.009 - 0.0125]
    )
    assert forward_delta(strikes[1], vols[1], 1.1, 1.0, False) == pytest.approx(-0.25, abs=1e-13)
    assert forward_delta(strikes[4], vols[4], 1.1, 1.0, True) == pytest.approx(0.10, abs=1e-13)


def test_bid_ask_tolerance_quadrature():
    tol = bid_ask_tolerance(0.0010, 0.0006, 0.0008, 0.0012, 0.0016)
    assert tol[2] == 0.0010
    assert tol[1] == pytest.approx(np.sqrt(0.0010**2 + 0.0006**2 + 0.0004**2))
    assert tol[0] == pytest.approx(np.sqrt(0.0010**2 + 0.0012**2 + 0.0008**2))
    assert tol[0] == tol[4] and tol[1] == tol[3]


def test_five_point_beta1_calibration_recovers_parameters():
    F, T, theta = 1.1, 1.0, (0.09, 1.0, 0.9, -0.25)
    q = quotes_from_vol_function(lambda K: hagan_implied_vol(K, F, T, *theta), F, T)
    strikes, vols = five_point_smile(q["atm"], q["rr25"], q["bf25"], q["rr10"], q["bf10"], F, T)
    assert np.allclose(vols, hagan_implied_vol(strikes, F, T, *theta), atol=1e-12)
    params, rms = fit_sabr_beta1(strikes, vols, F, T)
    assert params == pytest.approx([0.09, 0.9, -0.25], abs=1e-7)
    assert rms < 1e-9


def test_profile_beta_known_answer_and_shares():
    K = np.exp(np.linspace(np.log(0.7), np.log(1.4), 9))
    true = (0.2, 0.5, 0.6, -0.3)
    vols = hagan_implied_vol(K, 1.0, 1.0, *true)
    grid = np.linspace(0.0, 1.0, 11)
    prof = profile_beta(K, vols, 1.0, 1.0, grid)
    assert prof.rms[5] < 1e-8 and prof.rho[5] == pytest.approx(-0.3, abs=1e-6)
    assert np.argmin(prof.rms) == 5
    assert prof.nu2T[5] == pytest.approx(0.36, abs=1e-6)
    assert prof.share_within(1e-6) == pytest.approx(1 / 11)
    assert prof.share_within(1.0) == 1.0
    tol = np.full(K.size, 1e-3)
    assert prof.share_within(tol, K, vols, 1.0, 1.0) <= prof.share_within(1.0)


def test_exp10_synthetic_shares_match_paper_and_market_part_flagged(tmp_path):
    res = e10.main(quick=True, out_dir=tmp_path)
    assert "synthetic" in res["market_data_portion"]
    for tol, paper in cfg.PAPER_EXP10_SYNTH_SHARES.items():
        assert res["synthetic_profile"]["shares"][str(tol)] == pytest.approx(paper, abs=0.005)
    assert res["delta_roundtrip"]["max_abs_delta_error"] < 1e-12
