"""Tests of the Heston / Bates joint calibration module (paper Sec. 9.4): pricer accuracy, recovery, nesting, diagnostics."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gamma

from src import black, config as cfg, heston_bates_fit as hb
from src.heston import BatesParams, HestonParams, heston_implied_vols

TRUE = np.array([0.012, 1.5, 0.015, 0.5, -0.4])
F, TENORS = 1.1, np.array([1 / 12, 0.25, 1.0])


def synthetic_quotes(params: np.ndarray, tenors: np.ndarray = TENORS, n_cos: int = 2048) -> hb.Quotes:
    """Quotes whose vols are the model's own vols at strikes F exp(z sqrt(theta T)), z in +-1.3, +-0.7, 0."""
    z = np.array([-1.3, -0.7, 0.0, 0.7, 1.3])
    strikes = F * np.exp(z[None, :] * np.sqrt(params[2] * tenors)[:, None])
    q = hb.Quotes(tenors, np.full(tenors.size, F), strikes, np.full(strikes.shape, 0.1), np.full(tenors.size, 3e-3))
    vols = hb.model_vols(params, q, n_cos, cfg.EXP12_COS_L_REFERENCE)
    return hb.Quotes(q.T, q.F, q.strikes, vols, q.tol)


@pytest.mark.parametrize("case", cfg.EXP12_VALIDATION_CASES[:3] + cfg.EXP12_VALIDATION_CASES[4:])
def test_reference_cos_matches_gil_pelaez(case: tuple[float, ...]) -> None:
    err = hb.cos_vs_gil_pelaez(case, cfg.EXP12_COS_N_REFERENCE, cfg.EXP12_COS_L_REFERENCE)
    assert err < 1e-10


def test_heston_and_bates_production_cos_error_small() -> None:
    assert hb.cos_vs_gil_pelaez(cfg.EXP12_VALIDATION_CASES[0], hb.COS_N) < 1e-9
    assert hb.cos_vs_gil_pelaez(cfg.EXP12_VALIDATION_CASES[3], hb.COS_N) < 1e-7


def test_black_inversion_roundtrip() -> None:
    K = F * np.exp(np.array([-0.3, -0.1, 0.0, 0.05, 0.2]))
    vol = np.array([0.31, 0.12, 0.08, 0.1, 0.25])
    T = 0.4
    price = np.where(K >= F, black.black_price(F, K, T, vol, True), black.black_price(F, K, T, vol, False))
    rec = hb.otm_black_vols(price, np.full(K.shape, F), K, np.full(K.shape, T))
    assert np.max(np.abs(rec - vol)) < 1e-9


def test_model_vols_match_exact_heston_implied_vols() -> None:
    q = synthetic_quotes(TRUE)
    exact = np.array([heston_implied_vols(F, q.strikes[i], q.T[i], HestonParams(*TRUE)) for i in range(q.n_tenor)])
    assert np.max(np.abs(q.vols - exact)) < 1e-7


def test_bates_with_zero_intensity_reduces_to_heston() -> None:
    q = synthetic_quotes(TRUE)
    bates0 = np.concatenate([TRUE, [0.0, -0.05, 0.1]])
    assert np.max(np.abs(hb.model_vols(bates0, q) - hb.model_vols(TRUE, q))) < 1e-12
    jump = np.concatenate([TRUE, [1.0, -0.05, 0.1]])
    assert np.max(np.abs(hb.model_vols(jump, q) - hb.model_vols(TRUE, q))) > 1e-3


def test_heston_recovers_synthetic_parameters() -> None:
    q = synthetic_quotes(TRUE)
    fit = hb.fit_heston(q)
    assert fit.rms < 1e-6
    assert np.allclose(fit.params, TRUE, rtol=0.02)


def test_bates_fit_nests_heston_and_recovers_jump_smile() -> None:
    q = synthetic_quotes(TRUE)
    heston = hb.fit_heston(q)
    assert hb.fit_bates(q, heston.params)[0].rms <= heston.rms + 1e-6
    true_bates = np.array([0.01, 1.5, 0.012, 0.4, -0.3, 0.8, -0.04, 0.08])
    qj = synthetic_quotes(true_bates)
    h, b = hb.fit_heston(qj), hb.fit_bates(qj, hb.fit_heston(qj).params)[0]
    assert b.rms < 0.2 * h.rms and b.rms < 1 * hb.BP


def test_feller_ratio_and_jump_share() -> None:
    assert hb.feller_ratio(np.array([0.04, 2.0, 0.04, 0.4, -0.5])) == pytest.approx(1.0)
    assert hb.feller_ratio(np.array([0.04, 1.0, 0.02, 0.8, -0.5])) == pytest.approx(0.0625)
    p = np.array([0.01, 1.0, 0.01, 0.3, 0.0, 2.0, 0.1, 0.2])
    jump = 2.0 * (0.1**2 + 0.2**2)
    assert hb.jump_variance_share(p) == pytest.approx(jump / (0.01 + jump))


def test_on_bound_flags() -> None:
    inner = np.array([0.01, 1.0, 0.01, 0.3, 0.0, 0.5, 0.0, 0.1])
    assert not hb.on_bound(inner)
    assert hb.on_bound(np.where(np.arange(8) == 7, hb.UPPER[7], inner))
    assert hb.on_bound(np.where(np.arange(8) == 5, hb.LOWER[5], inner))


def test_stationary_band_and_curvature_spread() -> None:
    kappa, theta, xi = 2.0, 0.04, 0.5
    lo, hi = hb.stationary_band(kappa, theta, xi)
    shape, scale = 2 * kappa * theta / xi**2, xi**2 / (2 * kappa)
    assert gamma.cdf([lo, hi], shape, scale=scale) == pytest.approx([0.01, 0.99])
    assert hb.curvature_spread(np.array([0.04, kappa, theta, xi, -0.5])) == pytest.approx(hi / lo)
    assert gamma.mean(shape, scale=scale) == pytest.approx(theta)


def test_soft_direction_shares_are_a_distribution_and_kappa_is_soft() -> None:
    q = synthetic_quotes(TRUE)
    eig, shares = hb.soft_direction(TRUE, q)
    assert np.all(np.diff(eig) >= 0) and eig[0] > 0
    assert shares.sum() == pytest.approx(1.0) and np.all(shares >= 0)
    assert np.argmax(shares) in (1, 3)


def test_kappa_profile_holds_kappa_and_cannot_beat_the_optimum() -> None:
    q = synthetic_quotes(TRUE)
    grid = np.array([0.5, 1.5, 4.0])
    fits = hb.profile_fixed(q, TRUE, 1, grid)
    assert np.allclose([f.params[1] for f in fits], grid)
    assert fits[1].rms < 1e-6
    assert fits[0].rms > fits[1].rms and fits[2].rms > fits[1].rms


def test_inside_tolerance() -> None:
    q = synthetic_quotes(TRUE)
    res = np.full(q.vols.size, 2e-3)
    assert hb.inside_tolerance(res, q) and not hb.inside_tolerance(res, q, 1e-3)
    res[3] = 4e-3
    assert not hb.inside_tolerance(res, q)


def test_quotes_from_rows_sorts_by_tenor_and_keeps_five_strikes() -> None:
    rows = pd.DataFrame({"tenor": ["3M", "1M"], "T": [0.25, 1 / 12], "F": [1.1, 1.1], "atm": [0.08, 0.07], "rr25": [-0.01, -0.008],
                         "bf25": [0.002, 0.0015], "rr10": [-0.02, -0.015], "bf10": [0.006, 0.004], "tol_proxy": [0.003, 0.002]})
    q = hb.quotes_from_rows(rows)
    assert q.T.tolist() == [1 / 12, 0.25] and q.strikes.shape == (2, 5)
    assert np.all(np.diff(q.strikes, axis=1) > 0) and q.vols[0, 2] == pytest.approx(0.07)


def test_params_roundtrip_through_free_coordinates() -> None:
    p = np.array([0.01, 1.0, 0.02, 0.3, -0.4, 0.5, -0.02, 0.1])
    assert np.allclose(hb.from_free(hb.to_free(p)), p, rtol=1e-12)
    assert isinstance(BatesParams(*p).lam, float)


def test_log_band_handles_underflowing_quantiles() -> None:
    lo, hi = hb.stationary_log_band(0.2, 0.001, 3.0)
    assert np.isfinite([lo, hi]).all() and hi > lo
    assert hb.stationary_log_band(2.0, 0.04, 0.5) == pytest.approx(np.log(hb.stationary_band(2.0, 0.04, 0.5)))
    assert hb.curvature_log_spread(np.array([0.01, 0.2, 0.001, 3.0, 0.0])) == pytest.approx(hi - lo)
