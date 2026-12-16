"""Tests of the geodesic solvers (paper Sec. 7.2, 7.3, 9.3)."""

import numpy as np
import pytest

from src import geodesics, hyperbolic


@pytest.mark.parametrize("rho", [-0.7, -0.3, 0.4])
def test_p1_reduced_solver_matches_closed_form(rho: float) -> None:
    k = np.array([-0.5, -0.1, 0.02, 0.3, 1.0])
    d = geodesics.distance_to_strike_line_p_family(0.3, k, 0.7, rho, 1.0)
    ref = np.array([hyperbolic.sabr_distance(1.0, 0.3, np.exp(x), 1.0, 0.7, rho) for x in k])
    assert np.max(np.abs(d / ref - 1.0)) < 2e-5


def test_distance_symmetric_under_reflection() -> None:
    d1 = geodesics.distance_to_strike_line_p_family(0.2, 0.15, 0.5, -0.6, 0.5)
    d2 = geodesics.distance_to_strike_line_p_family(0.2, -0.15, 0.5, 0.6, 0.5)
    assert d1 == pytest.approx(d2, rel=1e-12)


def test_geometric_smile_atm_limit() -> None:
    smile = geodesics.geometric_smile_p_family(0.2, np.array([-1e-4, 0.0, 1e-4]), 0.3, -0.5, 0.0)
    assert np.allclose(smile, 0.2, rtol=1e-3)


def test_vectorised_equals_scalar() -> None:
    k = np.linspace(-0.3, 0.3, 7)
    vec = geodesics.distance_to_strike_line_p_family(0.25, k, 0.6, -0.4, 0.3)
    sc = [geodesics.distance_to_strike_line_p_family(0.25, x, 0.6, -0.4, 0.3) for x in k]
    assert np.allclose(vec, sc, rtol=1e-13)


def test_unit_speed_conserved() -> None:
    metric = geodesics.heston_metric(-0.7, 0.3)
    q0 = np.array([0.0, 0.04])
    for psi in (-1.0, 0.4, 1.3):
        sol = geodesics.shoot_geodesic(metric, q0, geodesics.unit_initial_velocity(metric, q0, psi), 1.0,
                                       t_eval=np.linspace(0, 1, 101))
        assert geodesics.unit_speed_error(metric, sol) < 1e-12


@pytest.mark.parametrize("k", [-0.2, 0.05, 0.4])
def test_general_solver_matches_reduced_solver_for_heston(k: float) -> None:
    """Heston in (x, v) is the p = 0 family with sigma = sqrt(v), nu = xi / 2."""
    rho, xi, v0 = -0.7, 0.3, 0.04
    d = geodesics.geodesic_distance_general(geodesics.heston_metric(rho, xi), np.array([0.0, v0]), k)
    ref = geodesics.distance_to_strike_line_p_family(np.sqrt(v0), k, xi / 2, rho, 0.0)
    assert d == pytest.approx(ref, rel=1e-8)


def test_general_solver_refinement_stability() -> None:
    metric = geodesics.heston_metric(-0.7, 0.3)
    q0 = np.array([0.0, 0.04])
    coarse = geodesics.geodesic_distance_general(metric, q0, 0.4, rtol=1e-10, atol=1e-13)
    fine = geodesics.geodesic_distance_general(metric, q0, 0.4)
    assert abs(coarse / fine - 1.0) < 1e-9


def test_discretised_minimiser_near_money_vs_deep_otm_strong_correlation() -> None:
    rho, xi, v0 = -0.97, 0.3, 0.04
    metric = geodesics.heston_metric(rho, xi)
    q0 = np.array([0.0, v0])
    errs = {}
    for k in (0.02, 0.7):
        d = geodesics.distance_to_strike_line_p_family(np.sqrt(v0), k, xi / 2, rho, 0.0)
        errs[k] = geodesics.discretised_length_distance(metric, q0, k, 100) / d - 1.0
    assert abs(errs[0.02]) < 2e-3
    assert errs[0.7] > 0.03
