"""Tests of the vol-elasticity family fits (paper Sec. 9.3)."""

import numpy as np
import pytest

from src import config as cfg
from src.fx_smile import five_point_smile, quotes_from_vol_function
from src.geodesics import geometric_smile_p_family
from src.hyperbolic import sabr_distance
from src.p_family_fit import BP, closed_form_check, fit_all_p, fit_p_family, reduced_smile, smile_from_params

K_FX = np.log(five_point_smile(0.08, -0.006, 0.002, -0.012, 0.006, 1.1, 1.0 / 12.0)[0] / 1.1)


@pytest.mark.parametrize("p", cfg.EXP11_P_GRID)
def test_exact_recovery_of_generating_parameters(p: float) -> None:
    truth = (0.08, 1.4, -0.35)
    vols = smile_from_params(*truth, p, K_FX)
    fit = fit_p_family(K_FX, vols, p)
    assert fit.rms < 1e-9
    assert np.allclose([fit.sigma0, fit.nu_eff, fit.rho], truth, atol=1e-6)
    assert fit.nu == pytest.approx(truth[1] * truth[0] ** (1.0 - p), rel=1e-6)


def test_p1_smile_equals_sabr_closed_form() -> None:
    sigma0, nu, rho = 0.09, 0.8, -0.4
    smile = geometric_smile_p_family(sigma0, K_FX, nu, rho, 1.0)
    closed = np.abs(K_FX) / sabr_distance(1.0, sigma0, np.exp(K_FX), 1.0, nu, rho)
    assert np.max(np.abs(smile - closed)) < 1e-9
    assert closed_form_check(cfg.EXP11_CLOSED_FORM_CASES, cfg.EXP11_CLOSED_FORM_K) < 2e-5


@pytest.mark.parametrize("p", [0.0, 0.5, 1.5, 2.0])
def test_scaling_invariance(p: float) -> None:
    sigma0, nu_eff, rho = 0.12, 0.9, 0.3
    direct = smile_from_params(sigma0, nu_eff, rho, p, K_FX)
    assert np.allclose(direct, reduced_smile(sigma0, nu_eff, rho, p, K_FX), rtol=1e-6)
    assert np.allclose(direct, sigma0 * smile_from_params(1.0, nu_eff, rho, p, K_FX / sigma0), rtol=1e-6)


def test_data_from_one_exponent_is_best_fitted_by_that_exponent() -> None:
    vols = smile_from_params(0.08, 1.2, -0.3, 0.5, K_FX)
    fits = fit_all_p(K_FX, vols)
    rms = np.array([f.rms for f in fits])
    assert np.argmin(rms) == cfg.EXP11_P_GRID.index(0.5)
    assert rms.min() < 1e-9


def test_fit_of_perturbed_smile_has_rms_of_noise_order() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0 * BP, K_FX.size)
    vols = smile_from_params(0.08, 1.2, -0.3, 1.0, K_FX) + noise
    fit = fit_p_family(K_FX, vols, 1.0)
    assert 0.0 < fit.rms <= np.sqrt(np.mean(noise**2)) + 1e-12
