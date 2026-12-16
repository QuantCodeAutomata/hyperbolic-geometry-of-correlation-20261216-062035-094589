"""Tests of the Heston / Bates characteristic functions, COS pricer, Gil-Pelaez reference, Monte Carlo and CIR quantiles."""

import numpy as np
import pytest
from scipy.stats import ncx2

from src import black, heston

PARAMS = heston.HestonParams(0.04, 2.0, 0.04, 0.3, -0.7)
BATES0 = heston.BatesParams(*PARAMS, 0.0, -0.1, 0.15)
F = 100.0
K = np.array([80.0, 90.0, 100.0, 110.0, 120.0])


def test_cf_normalisation_and_martingale() -> None:
    cf = heston.forward_cf(0.5, PARAMS)
    assert abs(cf(np.array([0.0]))[0] - 1.0) < 1e-14
    assert abs(cf(np.array([-1j]))[0] - 1.0) < 1e-12


def test_bates_martingale_and_lam_zero_equals_heston() -> None:
    bates = heston.BatesParams(*PARAMS, 0.5, -0.1, 0.15)
    assert abs(heston.forward_cf(0.5, bates)(np.array([-1j]))[0] - 1.0) < 1e-12
    u = np.linspace(-20, 20, 41)
    assert np.allclose(heston.forward_cf(0.5, BATES0)(u), heston.forward_cf(0.5, PARAMS)(u), rtol=1e-14)
    assert np.allclose(heston.bates_implied_vols(F, K, 0.25, BATES0), heston.heston_implied_vols(F, K, 0.25, PARAMS), atol=1e-12)


@pytest.mark.parametrize("T", [1 / 12, 0.25, 1.0])
def test_cos_matches_gil_pelaez(T: float) -> None:
    cf = heston.forward_cf(T, PARAMS)
    cos, gp = heston.cos_call_prices(F, K, T, cf), heston.gil_pelaez_call(F, K, T, cf)
    liquid = gp > 1e-2
    assert np.max(np.abs(cos - gp)[liquid] / gp[liquid]) < 1e-11
    assert np.max(np.abs(cos - gp)) < 1e-11


def test_black_scholes_limit_small_vol_of_variance() -> None:
    params = heston.HestonParams(0.04, 2.0, 0.04, 1e-3, 0.0)
    T = 0.5
    cos = heston.cos_call_prices(F, K, T, heston.forward_cf(T, params))
    assert np.max(np.abs(cos / black.black_price(F, K, T, 0.2, True) - 1.0)) < 1e-5
    assert np.allclose(heston.heston_implied_vols(F, K, T, params), 0.2, atol=1e-5)


def test_put_call_parity() -> None:
    cf = heston.forward_cf(0.25, PARAMS)
    assert np.allclose(heston.cos_prices(F, K, 0.25, cf, True) - heston.cos_prices(F, K, 0.25, cf, False), F - K, atol=1e-10)


def test_implied_vols_reprice_otm_options() -> None:
    T = 1 / 52
    k = np.array([80.0, 95.0, 105.0, 120.0])
    vols = heston.heston_implied_vols(F, k, T, PARAMS)
    prices = heston.carr_madan_otm(F, k, T, heston.forward_cf(T, PARAMS))
    rebuilt = [heston._otm_black_price(F, kk, T, v) for kk, v in zip(k, vols)]
    assert np.allclose(rebuilt, prices, rtol=1e-10)
    assert vols[0] > vols[1] > vols[2] > vols[3]


def test_monte_carlo_within_standard_error() -> None:
    T = 0.5
    cos = heston.cos_call_prices(F, K, T, heston.forward_cf(T, PARAMS))
    mc, se = heston.heston_mc_call(F, K, T, PARAMS, 100_000, 50, 1)
    assert np.all(np.abs(mc - cos) < 4.0 * se)


def test_cir_quantiles_exact_transition() -> None:
    q = heston.cir_variance_quantiles(0.04, 2.0, 0.04, 0.3, 1.0, [0.01, 0.99])
    assert q[0] == pytest.approx(0.0023, abs=5e-5) and q[1] == pytest.approx(0.138, abs=5e-4)
    c = 0.3**2 * (1 - np.exp(-2.0)) / 8.0
    sample = c * ncx2.rvs(4 * 2.0 * 0.04 / 0.09, 0.04 * np.exp(-2.0) / c, size=200_000, random_state=3)
    assert np.quantile(sample, [0.01, 0.99]) == pytest.approx(q, rel=0.03)
    assert heston.cir_variance_quantiles(0.04, 2.0, 0.04, 0.3, 1e-8, 0.5) == pytest.approx(0.04, rel=1e-3)
