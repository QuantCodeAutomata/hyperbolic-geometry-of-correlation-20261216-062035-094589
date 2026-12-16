"""Tests of the curvature of the p-family and Heston metrics (paper eq. (22), Proposition 8, Sec. 9)."""

import numpy as np
import pytest
import sympy as sp

from src import curvature

EQ22 = curvature.NU**2 * (curvature.P - 2) * curvature.SIGMA ** (2 * (curvature.P - 1))


def test_p_family_curvature_symbolic_matches_eq22() -> None:
    assert sp.simplify(curvature.p_family_curvature_symbolic() - EQ22) == 0


@pytest.mark.parametrize("beta", [sp.Rational(1, 2), sp.Integer(1)])
def test_curvature_independent_of_beta_and_rho(beta: sp.Expr) -> None:
    k = curvature.p_family_curvature_symbolic(beta)
    assert sp.simplify(k - EQ22) == 0
    assert not sp.simplify(k).has(curvature.RHO)


def test_proposition_8_constant_curvature_only_p1_p2() -> None:
    assert curvature.constant_curvature_exponents() == [1, 2]
    sigma = np.array([0.1, 0.5, 1.3])
    assert np.allclose(curvature.p_family_curvature(sigma, 0.7, 1.0), -0.49)
    assert np.allclose(curvature.p_family_curvature(sigma, 0.7, 2.0), 0.0)
    assert np.ptp(curvature.p_family_curvature(sigma, 0.7, 0.5)) > 0.1


@pytest.mark.parametrize("chart", ["xv", "Sv"])
def test_heston_curvature_rho_cancels(chart: str) -> None:
    k = curvature.heston_curvature_symbolic(chart)
    assert sp.simplify(k + curvature.XI**2 / (2 * curvature.V)) == 0
    assert not k.has(curvature.RHO)


def test_heston_numeric_value_fig3a() -> None:
    assert curvature.heston_curvature(0.04, 0.3) == pytest.approx(-1.125)


def test_heston_is_p0_family_with_half_xi() -> None:
    assert curvature.p_family_curvature(np.sqrt(0.04), 0.15, 0.0) == pytest.approx(curvature.heston_curvature(0.04, 0.3))


@pytest.mark.parametrize("p", [0.0, 0.5, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("rho", [-0.7, 0.4])
def test_finite_difference_curvature(p: float, rho: float) -> None:
    nu, s = 0.7, 0.3
    h = 0.01 * s
    k_fd = curvature.gauss_curvature_fd(curvature.p_family_metric_numeric(nu, rho, p), np.array([0.0, s]), (h, h), 8)
    assert abs(k_fd - curvature.p_family_curvature(s, nu, p)) < 1e-8 * nu**2 * s ** (2 * (p - 1))
