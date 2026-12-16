"""Tests for src/sabr.py: Hagan formula, complex-step derivatives, smile metric, BL density, Fisher metric."""

import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.stats import lognorm

from src.sabr import (
    bl_density,
    complex_step_jacobian,
    fisher_metric,
    flat_weights,
    hagan_implied_vol,
    richardson_jacobian,
    smile_fun,
    smile_metric_G,
    soft_direction,
    strike_grid,
    vega_weights,
)

THETA0 = np.array([0.25, 0.6, 0.5, -0.4])


def mp_hagan(K: float, F: float, T: float, a: float, b: float, n: float, r: float) -> float:
    """High-precision reference of eq. (A.69) (mpmath, 40 digits)."""
    mp.mp.dps = 40
    K, F, T, a, b, n, r = (mp.mpf(x) for x in (K, F, T, a, b, n, r))
    L = mp.log(F / K)
    fk = (F * K) ** ((1 - b) / 2)
    z = n / a * fk * L
    zx = 1 if z == 0 else z / mp.log((mp.sqrt(1 - 2 * r * z + z * z) + z - r) / (1 - r))
    corr = (1 - b) ** 2 / 24 * a * a / fk**2 + r * b * n * a / (4 * fk) + (2 - 3 * r * r) / 24 * n * n
    return float(a / (fk * (1 + (1 - b) ** 2 / 24 * L**2 + (1 - b) ** 4 / 1920 * L**4)) * zx * (1 + corr * T))


@pytest.mark.parametrize(
    "theta",
    [
        (0.25, 0.6, 0.5, -0.4),
        (0.3, 0.5, 0.9, 0.999),
        (0.3, 0.5, 0.9, -0.999),
        (0.2, 1.0, 0.3, 0.99999),
        (0.04, 0.0, 0.4, 0.2),
    ],
)
def test_hagan_matches_high_precision(theta):
    K = np.array([0.01, 0.5, 0.9, 0.99, 0.9999, 1.0, 1.0001, 1.01, 1.2, 2.0, 5.0])
    vol = hagan_implied_vol(K, 1.0, 1.0, *theta)
    ref = np.array([mp_hagan(k, 1.0, 1.0, *theta) for k in K])
    assert np.max(np.abs(vol / ref - 1)) < 1e-12


def test_atm_closed_form_and_leading_order():
    a, b, n, r, F, T = 0.25, 0.6, 0.5, -0.4, 1.3, 2.0
    lead = a / F ** (1 - b)
    corr = (
        (1 - b) ** 2 / 24 * a**2 / F ** (2 - 2 * b) + r * b * n * a / (4 * F ** (1 - b)) + (2 - 3 * r * r) * n * n / 24
    )
    assert hagan_implied_vol(np.array([F]), F, T, a, b, n, r, include_time_correction=False)[0] == pytest.approx(
        lead, rel=1e-14
    )
    assert hagan_implied_vol(np.array([F]), F, T, a, b, n, r)[0] == pytest.approx(lead * (1 + corr * T), rel=1e-14)


def test_series_branch_is_continuous():
    eps = 1e-2 / (0.5 / 0.25)  # z = +-1e-2 for F = K ~ 1
    K = np.exp(np.array([-1, 1]) * eps)
    left = hagan_implied_vol(K * (1 + 1e-9), 1.0, 1.0, *THETA0)
    right = hagan_implied_vol(K * (1 - 1e-9), 1.0, 1.0, *THETA0)
    assert np.max(np.abs(left - right)) < 1e-8


def test_lognormal_limit():
    K = strike_grid(0.6, 1.6, 7)
    assert np.allclose(hagan_implied_vol(K, 1.0, 1.0, 0.3, 1.0, 1e-8, 0.0), 0.3, atol=1e-10)


def test_complex_inputs_are_supported():
    K = strike_grid(0.6, 1.6, 5)
    z = hagan_implied_vol(K, 1.0, 1.0, *(THETA0 + 1e-30j))
    assert np.iscomplexobj(z)
    assert np.allclose(z.real, hagan_implied_vol(K, 1.0, 1.0, *THETA0), rtol=1e-14)


def test_complex_step_matches_richardson_and_analytic_atm_alpha_derivative():
    K = strike_grid(0.6, 1.6, 13)
    f = smile_fun(1.0, K, 1.0)
    Jc, Jr = complex_step_jacobian(f, THETA0), richardson_jacobian(f, THETA0)
    assert np.max(np.abs(Jc - Jr) / np.abs(Jc)) < 1e-9
    a, b, n, r, F, T = *THETA0, 1.0, 1.0
    atm = smile_fun(F, np.array([F]), T)
    d_alpha = complex_step_jacobian(atm, THETA0)[0, 0]
    exact = F ** (b - 1) * (
        1
        + (1 - b) ** 2 / 24 * 3 * a**2 / F ** (2 - 2 * b) * T
        + r * b * n * 2 * a / (4 * F ** (1 - b)) * T
        + (2 - 3 * r * r) / 24 * n * n * T
    )
    assert d_alpha == pytest.approx(exact, rel=1e-13)


def test_weights():
    K = strike_grid(0.6, 1.6, 13)
    vols = hagan_implied_vol(K, 1.0, 1.0, *THETA0)
    w = vega_weights(1.0, K, 1.0, vols)
    assert w.sum() == pytest.approx(1.0) and np.all(w > 0)
    assert abs(K[w.argmax()] - 1.0) < 0.1
    assert np.allclose(flat_weights(K), 1 / 13)


def test_metric_psd_and_paper_soft_direction_at_T1():
    K = strike_grid(0.6, 1.6, 13)
    w = vega_weights(1.0, K, 1.0, hagan_implied_vol(K, 1.0, 1.0, *THETA0))
    G = smile_metric_G(THETA0, 1.0, K, 1.0, w)
    assert np.allclose(G, G.T)
    vals, vecs, cond = soft_direction(G)
    assert np.all(np.diff(vals) > 0) and vals[0] > 0
    assert cond == pytest.approx(3.65e5, rel=0.01)
    v = vecs[:, 0] * np.sign(-vecs[1, 0])
    assert np.allclose(v, [-0.006, -0.906, -0.158, 0.392], atol=2e-3)


def test_bl_density_lognormal_limit_and_normalisation():
    Kg = np.linspace(0.02, 6.0, 4000)
    f = bl_density(np.array([0.3, 1.0, 1e-8, 0.0]), 1.0, Kg, 1.0)
    s = 0.3
    exact = lognorm.pdf(Kg, s, scale=np.exp(-0.5 * s * s))
    assert np.max(np.abs(f - exact)) < 1e-6
    f0 = bl_density(THETA0, 1.0, Kg, 1.0)
    assert np.all(f0 > 0)
    assert trapezoid(f0, Kg) == pytest.approx(1.0, abs=1e-3)
    assert trapezoid(f0 * Kg, Kg) == pytest.approx(1.0, abs=1e-4)


def test_fisher_metric_of_lognormal_family():
    Kg = np.linspace(0.02, 8.0, 6000)
    G = fisher_metric(np.array([0.3, 1.0, 1e-8, 0.0]), 1.0, 1.0, Kg)
    assert G[0, 0] == pytest.approx(1.0 + 2.0 / 0.3**2, rel=2e-3)
    assert np.allclose(G, G.T)


def test_remark7_negative_density_at_large_nu2T():
    Kg = np.linspace(0.02, 4.0, 4000)
    f = bl_density(THETA0, 1.0, Kg, 5.0)
    assert f.min() == pytest.approx(-1.14, abs=5e-3)
    assert (f < 0).sum() > 0
    assert np.all(bl_density(THETA0, 1.0, Kg, 1.0) > 0)
