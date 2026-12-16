"""Tests of the McKean heat kernel on H^2 and its Varadhan form (paper Sec. 8, Fig. 4d)."""

import numpy as np
import pytest

from src.heat_kernel import (heat_equation_residual, mckean_kernel, relative_error, total_mass, varadhan_kernel)


@pytest.mark.parametrize("tau", [0.01, 0.1, 0.5, 2.0])
def test_kernel_integrates_to_one(tau: float) -> None:
    assert total_mass(tau) == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("d, tau", [(0.5, 0.1), (1.0, 0.3), (2.0, 0.05), (3.0, 0.5)])
def test_kernel_solves_heat_equation(d: float, tau: float) -> None:
    """d_tau p = (1/2) Laplace-Beltrami p, with radial Laplacian p'' + coth(d) p'."""
    assert heat_equation_residual(d, tau) < 1e-6


def test_small_time_gaussian_limit_at_origin() -> None:
    tau = 1e-4
    assert mckean_kernel(0.0, tau) * 2 * np.pi * tau == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("d", [0.0, 0.5, 1.0, 2.0, 5.0])
def test_relative_error_with_volume_factor_is_linear_in_time(d: float) -> None:
    taus = np.array([1e-3, 1e-2, 1e-1])
    err = np.array([relative_error(d, t) for t in taus])
    assert np.polyfit(np.log(taus), np.log(err), 1)[0] == pytest.approx(1.0, abs=0.03)
    assert err[0] / taus[0] == pytest.approx(1.0 / 6.0, rel=0.15)


def test_error_independent_of_distance_up_to_few_percent() -> None:
    errs = [relative_error(d, 1e-2) for d in (0.0, 0.5, 1.0, 2.0)]
    assert max(errs) / min(errs) < 1.1


def test_missing_volume_factor_gives_a_third_error_at_d2() -> None:
    """Without sqrt(d/sinh d) the error tends to sqrt(sinh d / d) - 1 = 34.7% at d = 2 (paper: 32-36%)."""
    expected = np.sqrt(np.sinh(2.0) / 2.0) - 1.0
    assert relative_error(2.0, 1e-3, volume_factor=False) == pytest.approx(expected, abs=2e-3)
    assert varadhan_kernel(2.0, 0.1, True) < varadhan_kernel(2.0, 0.1, False)
