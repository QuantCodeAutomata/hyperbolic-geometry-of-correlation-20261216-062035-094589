"""Tests of src/hyperbolic.py and src/gauge.py: identities and known answers of the paper's Sec. 2-5."""

import numpy as np
import pytest

from src.gauge import (apply_gauge, gauge_distance_difference, gauge_smile_discrepancy_bp, gauge_state,
                       gauge_strikes, mobius_apply, mobius_whitened)
from src.hyperbolic import (cev_arc_length, cev_arc_length_truncated, cev_coordinate, cev_inverse,
                            distance_to_vertical_geodesic, geometric_smile, hagan_smile, lemma1_numeric,
                            optimal_terminal_vol, poincare_distance, sabr_distance, sabr_distance_numeric,
                            strike_line_xi, whiten, x_hagan, x_hagan_decomposed)

F0, ALPHA, NU, RHO = 100.0, 0.25, 0.35, -0.4
K_GRID = np.geomspace(60.0, 150.0, 46)


def test_poincare_distance_known_values() -> None:
    assert poincare_distance(0.0, 1.0, 0.0, np.e) == pytest.approx(1.0, abs=1e-14)
    d = poincare_distance(0.3, 0.7, -1.2, 2.0)
    cosh_d = 1.0 + ((1.5) ** 2 + (1.3) ** 2) / (2 * 0.7 * 2.0)
    assert np.cosh(d) == pytest.approx(cosh_d, rel=1e-13)
    assert poincare_distance(0.3, 0.7, -1.2, 2.0, nu=0.35) == pytest.approx(d / 0.35, rel=1e-14)


def test_poincare_distance_is_a_metric() -> None:
    rng = np.random.default_rng(0)
    p = np.column_stack([rng.normal(size=(3, 40)).T[:, :1], rng.uniform(0.1, 3, (40, 1))])
    q, r = np.roll(p, 1, axis=0), np.roll(p, 2, axis=0)
    dpq, dqr, dpr = (poincare_distance(a[:, 0], a[:, 1], b[:, 0], b[:, 1]) for a, b in ((p, q), (q, r), (p, r)))
    assert np.all(dpr <= dpq + dqr + 1e-12)
    assert np.allclose(poincare_distance(p[:, 0], p[:, 1], q[:, 0], q[:, 1]), poincare_distance(q[:, 0], q[:, 1], p[:, 0], p[:, 1]))


@pytest.mark.parametrize("beta", [0.0, 0.3, 0.6, 0.9, 1.0])
def test_cev_roundtrip(beta: float) -> None:
    F = np.geomspace(0.5, 300.0, 20)
    assert np.allclose(cev_inverse(cev_coordinate(F, beta), beta), F, rtol=1e-13)


def test_cev_scaling_property() -> None:
    x, A, beta = np.array([3.0, 7.0, 15.0]), 1.7, 0.6
    assert np.allclose(cev_inverse(A * x, beta), A ** (1 / (1 - beta)) * cev_inverse(x, beta), rtol=1e-13)


def test_whiten_gives_unit_metric() -> None:
    xi, eta = whiten(0.5, 0.2, NU, RHO)
    assert eta == pytest.approx(0.2 / NU)
    assert xi == pytest.approx((0.5 - RHO * 0.2 / NU) / np.sqrt(1 - RHO**2))


def test_lemma1_numeric_matches_closed_form() -> None:
    rng = np.random.default_rng(1)
    for xi, eta, c in zip(rng.uniform(-3, 3, 25), rng.uniform(0.05, 5, 25), rng.uniform(-3, 3, 25)):
        d_num, t_star = lemma1_numeric(xi, eta, c)
        assert d_num == pytest.approx(float(distance_to_vertical_geodesic(xi, eta, c)), abs=1e-7)
        assert t_star == pytest.approx(np.hypot(xi - c, eta), rel=1e-6)
        assert np.sinh(d_num) == pytest.approx(abs(xi - c) / eta, rel=1e-7)


@pytest.mark.parametrize("rho", [-0.7, -0.2, 0.0, 0.5, 0.9])
def test_hypercycle_distance_is_artanh_rho(rho: float) -> None:
    eta = np.geomspace(0.05, 8.0, 30)
    x_K = 0.5
    c = x_K / np.sqrt(1 - rho**2)
    d = distance_to_vertical_geodesic(strike_line_xi(eta, x_K, rho), eta, c)
    assert np.allclose(d, abs(np.arctanh(rho)), atol=1e-13)


def test_x_hagan_decomposition_proposition3() -> None:
    z = np.linspace(-8, 8, 321)[:, None]
    rho = np.linspace(-0.95, 0.95, 21)[None, :]
    assert np.max(np.abs(x_hagan(z, rho) - x_hagan_decomposed(z, rho))) < 1e-11


def test_x_hagan_properties() -> None:
    z = np.linspace(-6, 6, 241)
    assert x_hagan(0.0, RHO) == pytest.approx(0.0, abs=1e-15)
    assert np.all(np.diff(x_hagan(z, RHO)) > 0)
    assert np.allclose(x_hagan(z, 0.0), np.arcsinh(z), atol=1e-13)
    h = 1e-6
    deriv = (x_hagan(z + h, RHO) - x_hagan(z - h, RHO)) / (2 * h)
    assert np.allclose(deriv, 1 / np.sqrt(1 - 2 * RHO * z + z**2), atol=1e-7)


@pytest.mark.parametrize("beta", [0.0, 0.3, 0.6, 0.9, 1.0])
def test_cev_arc_length_identity(beta: float) -> None:
    exact = cev_arc_length(F0, K_GRID, beta)
    assert np.allclose(exact, cev_coordinate(F0, beta) - cev_coordinate(K_GRID, beta), rtol=1e-10, atol=1e-12)


def test_arc_length_sign_and_series() -> None:
    assert np.all(np.sign(cev_arc_length(F0, K_GRID, 0.4)) == np.sign(np.log(F0 / K_GRID)))
    rel = np.abs(cev_arc_length_truncated(F0, K_GRID, 0.7) / cev_arc_length(F0, K_GRID, 0.7) - 1)
    assert rel.max() < 1e-9


def test_series_coefficients_are_sinh_series() -> None:
    y = 0.3
    series = 1 + y**2 / 6 + y**4 / 120
    omega, L = 0.6, y * 2 / 0.6
    assert series == pytest.approx(1 + omega**2 * L**2 / 24 + omega**4 * L**4 / 1920, rel=1e-14)


@pytest.mark.parametrize("beta,nu,rho", [(0.6, 0.35, -0.4), (0.3, 0.5, 0.3), (1.0, 0.35, -0.4), (0.0, 0.8, 0.7)])
def test_sabr_distance_matches_numerical_minimisation(beta: float, nu: float, rho: float) -> None:
    for K in (65.0, 90.0, 120.0, 148.0):
        d_num, sigma_opt = sabr_distance_numeric(F0, ALPHA, K, beta, nu, rho, return_sigma=True)
        assert sabr_distance(F0, ALPHA, K, beta, nu, rho) == pytest.approx(d_num, rel=1e-11)
        assert sigma_opt == pytest.approx(optimal_terminal_vol(F0, ALPHA, K, beta, nu, rho), rel=1e-6)


def test_distance_is_symmetric_under_reflection() -> None:
    z = 1.3
    assert x_hagan(z, 0.0) == pytest.approx(-x_hagan(-z, 0.0), abs=1e-14)


def test_geometric_smile_atm_limit_and_continuity() -> None:
    atm = float(geometric_smile(F0, F0, ALPHA, 0.6, NU, RHO))
    assert atm == pytest.approx(ALPHA * F0 ** (0.6 - 1.0), rel=1e-12)
    near = float(geometric_smile(F0, F0 * (1 + 1e-5), ALPHA, 0.6, NU, RHO))
    assert near == pytest.approx(atm, rel=1e-3)


def test_geometric_smile_equals_exact_hagan_form() -> None:
    for beta in (0.3, 0.6, 1.0):
        a = geometric_smile(F0, K_GRID, ALPHA, beta, NU, RHO)
        b = hagan_smile(F0, K_GRID, ALPHA, beta, NU, RHO, prefactor="exact", z_source="exact")
        assert np.allclose(a, b, rtol=1e-11)


def test_hagan_vs_exact_truncation_is_tiny() -> None:
    exact = hagan_smile(F0, K_GRID, 5.0, 0.3, NU, RHO, "exact", "exact")
    trunc = hagan_smile(F0, K_GRID, 5.0, 0.3, NU, RHO, "truncated", "exact")
    assert np.max(np.abs(trunc - exact)) * 1e4 < 0.1


def test_gauge_invariance_of_distance() -> None:
    dev = gauge_distance_difference(F0, ALPHA, K_GRID, 0.6, NU, RHO, 1.7, 0.35)
    assert np.max(np.abs(dev)) < 1e-12
    Fp, ap = gauge_state(F0, ALPHA, 0.6, 1.7, 0.35)
    assert Fp == pytest.approx(389.226, abs=5e-4)
    assert ap == pytest.approx(0.425)


def test_apply_gauge_and_mobius_agree() -> None:
    x_F, alpha, x_K = 15.77, 0.25, np.array([5.0, 12.0])
    xF2, a2, xK2 = apply_gauge(x_F, alpha, x_K, 1.7, 0.35, RHO)
    xi, eta = whiten(x_F, alpha, NU, RHO)
    xi2, eta2 = whiten(xF2, a2, NU, RHO)
    m_xi, m_eta = mobius_whitened(xi, eta, 1.7, 0.35, RHO)
    assert (xi2, eta2) == (pytest.approx(m_xi), pytest.approx(m_eta))
    assert np.allclose(xK2, 1.7 * x_K + 0.35)


def test_mobius_action_is_isometry() -> None:
    rng = np.random.default_rng(2)
    for _ in range(20):
        a, b, c = rng.uniform(0.3, 2.0), rng.normal(), rng.normal()
        d = (1 + b * c) / a
        z1, z2 = complex(*rng.normal(size=1), rng.uniform(0.2, 3)), complex(*rng.normal(size=1), rng.uniform(0.2, 3))
        w1, w2 = mobius_apply(z1, a, b, c, d), mobius_apply(z2, a, b, c, d)
        assert w1.imag > 0
        assert poincare_distance(w1.real, w1.imag, w2.real, w2.imag) == pytest.approx(
            float(poincare_distance(z1.real, z1.imag, z2.real, z2.imag)), rel=1e-10)


@pytest.mark.parametrize("A,C,beta,expected", [(1.7, 0.35, 0.6, 13.7), (1.0, 0.7, 0.6, 44.9), (1.7, 0.7, 1.0, 2075.5)])
def test_table2_nonzero_rows(A: float, C: float, beta: float, expected: float) -> None:
    nu, rho = NU, RHO
    bp = gauge_smile_discrepancy_bp(F0, ALPHA, K_GRID, beta, nu, rho, A, C)
    assert bp.max() == pytest.approx(expected, abs=0.06)


@pytest.mark.parametrize("A,C,beta", [(1.0, 0.7, 1.0), (2.2, 0.0, 0.6)])
def test_observable_subgroups_leave_smile_unchanged(A: float, C: float, beta: float) -> None:
    assert gauge_smile_discrepancy_bp(F0, ALPHA, K_GRID, beta, NU, RHO, A, C).max() < 1e-6
    Kp = gauge_strikes(K_GRID, beta, A, C)
    Fp, _ = gauge_state(F0, ALPHA, beta, A, C)
    assert np.allclose(np.log(Fp / Kp), np.log(F0 / K_GRID), atol=1e-13)
