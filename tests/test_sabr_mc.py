"""Tests of the beta = 1 SABR Monte Carlo against known answers (paper Sec. 8)."""

import numpy as np
import pytest

from src.black import black_price
from src.sabr_mc import (conditioned_mean_path, conditional_otm_price, euler_joint_price, geodesic_path, mc_smile,
                         rho0_functional, simulate_vol_paths)

F, T, ALPHA, NU = 1.0, 0.5, 0.3, 0.6


def test_integrated_variance_has_exact_mean() -> None:
    """E[V] = alpha^2 (e^{nu^2 T} - 1)/nu^2 and sigma_T is a lognormal martingale."""
    rng = np.random.default_rng(1)
    sig, var = simulate_vol_paths(rng, 200_000, 1.0, ALPHA, 1.0, 100)
    exact = ALPHA**2 * (np.exp(1.0) - 1.0)
    assert var.mean() == pytest.approx(exact, rel=3e-3)
    assert sig.mean() == pytest.approx(ALPHA, rel=3e-3)


def test_vanishing_vol_of_vol_recovers_black_scholes() -> None:
    K = F * np.exp(np.array([-0.3, 0.0, 0.3]))
    mc = mc_smile(F, K, T, ALPHA, 1e-4, -0.3, 40_000, 10, 3)
    ref = np.where(K >= F, black_price(F, K, T, ALPHA), black_price(F, K, T, ALPHA, False))
    assert np.all(np.abs(mc.price - ref) < 4 * mc.price_se + 1e-9)
    assert np.allclose(mc.vol, ALPHA, atol=5e-4)


def test_conditional_forward_is_a_martingale() -> None:
    rng = np.random.default_rng(2)
    sig, var = simulate_vol_paths(rng, 100_000, T, ALPHA, NU, 50)
    rho = -0.3
    fp = F * np.exp(rho * (sig - ALPHA) / NU - 0.5 * rho**2 * var)
    assert fp.mean() == pytest.approx(F, abs=4 * fp.std() / np.sqrt(fp.size))
    put_call = conditional_otm_price(sig, var, F, np.array([0.8, 1.25]), ALPHA, NU, rho)
    assert put_call.shape == (sig.size, 2) and np.all(put_call >= 0.0)


@pytest.mark.parametrize("rho", [-0.3, 0.0])
def test_conditional_mc_matches_brute_force_euler(rho: float) -> None:
    """The conditional (Romano-Touzi) price agrees with a joint log-Euler simulation; rho = 0 is the mixing formula."""
    K = F * np.exp(np.array([-0.4, 0.0, 0.4]))
    mc = mc_smile(F, K, T, ALPHA, NU, rho, 100_000, 50, 4)
    price, se = euler_joint_price(F, K, T, ALPHA, NU, rho, 200_000, 100, 5)
    assert np.all(np.abs(mc.price - price) < 4 * np.hypot(se, mc.price_se) + 2e-4)


def test_geodesic_endpoints_and_constant_hyperbolic_speed() -> None:
    p0, p1 = (0.2, 0.4), (0.9, 0.5)
    u = np.linspace(0, 1, 11)
    x, y = geodesic_path(p0, p1, u)
    assert (x[0], y[0]) == pytest.approx(p0) and (x[-1], y[-1]) == pytest.approx(p1)
    seg = 2 * np.arcsinh(np.hypot(np.diff(x), np.diff(y)) / (2 * np.sqrt(y[1:] * y[:-1])))
    assert np.allclose(seg, seg[0], rtol=1e-9)
    xv, yv = geodesic_path((0.3, 0.2), (0.3, 0.8), u)
    assert np.allclose(xv, 0.3) and yv[0] == pytest.approx(0.2) and yv[-1] == pytest.approx(0.8)


def test_conditioned_path_hits_the_target_and_starts_at_the_chart_origin() -> None:
    rho, nu, a, x_star = -0.4, 0.8, 0.3, 0.5
    cp = conditioned_mean_path(0.25, a, nu, rho, x_star, 20_000, 20, 7)
    s = np.sqrt(1 - rho**2)
    assert (cp.xi[0], cp.eta[0]) == pytest.approx((-rho * a / nu / s, a / nu))
    assert cp.xi[-1] == pytest.approx((x_star - rho * cp.eta[-1]) / s, abs=1e-9)
    assert cp.ess > 1000


def test_conditioned_mean_terminal_vol_matches_brute_force_at_nu_not_one() -> None:
    """E[eta_T | x_T = x] from the bridge weights equals the average over plain samples landing near x (chart xi = (x - rho eta)/s)."""
    rho, nu, a, x, T = -0.4, 0.8, 0.3, 0.5, 1.0
    cp = conditioned_mean_path(T, a, nu, rho, x, 200_000, 50, 3)
    rng = np.random.default_rng(4)
    sig, var = simulate_vol_paths(rng, 1_000_000, T, a, nu, 50)
    xt = rho * (sig - a) / nu - 0.5 * var + np.sqrt((1 - rho**2) * var) * rng.standard_normal(var.size)
    near = np.abs(xt - x) < 0.02
    eta = sig[near] / nu
    assert near.sum() > 5000
    assert cp.eta[-1] == pytest.approx(eta.mean(), abs=4 * eta.std() / np.sqrt(near.sum()) + 1e-3)


def test_rho0_functional_density_matches_mckean_kernel() -> None:
    """The bridge simulation reproduces the exact hyperbolic heat kernel (heat time nu^2 T) and the Jensen estimate."""
    r = rho0_functional(1.0, ALPHA, 0.8, 0.3, 0.3, 60_000, 50, 11)
    assert r.density_ratio == pytest.approx(1.0, abs=5e-3)
    assert 0.9 < r.functional < 1.0
    assert r.functional == pytest.approx(r.jensen_cumulant, rel=1e-4)
