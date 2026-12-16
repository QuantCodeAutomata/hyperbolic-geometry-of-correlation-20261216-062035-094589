"""Geodesics of the two-dimensional metrics g = a^{-1} induced by a diffusion matrix a (paper Sec. 7, 9).

Two solvers:

* Reduced solver for the p-family dF = sigma F dW1, dsigma = nu sigma^p dW2 (corr rho) in (x = log F, sigma):
  the metric is x-independent, so the momentum p_x = c is conserved. With H = 1/2 p^T a p = 1/2 and the
  transversality condition p_sigma = 0 on the strike line {x = k}, the terminal vol is 1/|c| and the geodesic
  is parametrised by the angle theta (sigma = sin(theta)/s, s = |c| sqrt(1 - rho^2)). The distance and the
  strike offset reduce to 1-D integrals in theta; the root in the initial angle is found by bisection (numba).
* General shooting solver (Christoffel symbols derived with sympy, integrated by scipy DOP853) for arbitrary
  2-D metrics, used for the Heston metric in (x = log S, v), plus a discretised-length minimiser for comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import sympy as sp
from numba import njit
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize

from src.curvature import SIGMA, V, X, christoffel_symbols, metric_from_diffusion

_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)
_ATM_ABS_K = 1e-10
_MAX_PANEL = 1.5


@njit(cache=True)
def _integrals(u0: float, u1: float, p: float, gx: np.ndarray, gw: np.ndarray) -> tuple[float, float, float]:
    """Integrals over u in [u0, u1] (u = log tan(theta/2)): D = int cosh^{p-1}, I2 = int sech^{3-p}, J = -int sech^{2-p} tanh."""
    n_pan = max(1, int(np.ceil(abs(u1 - u0) / _MAX_PANEL)))
    h = (u1 - u0) / n_pan
    D = 0.0
    I2 = 0.0
    J = 0.0
    for i in range(n_pan):
        mid = u0 + (i + 0.5) * h
        for j in range(gx.shape[0]):
            u = mid + 0.5 * h * gx[j]
            w = 0.5 * h * gw[j]
            ch = np.cosh(u)
            D += w * ch ** (p - 1.0)
            I2 += w * ch ** (p - 3.0)
            J -= w * ch ** (p - 2.0) * np.tanh(u)
    return D, I2, J


@njit(cache=True)
def _strike_offset(u0: float, uT: float, sc: float, sigma0: float, nu: float, rho: float, p: float,
                   gx: np.ndarray, gw: np.ndarray) -> tuple[float, float]:
    """Strike offset k and distance d of the geodesic leaving angle theta0 = 2 atan(e^u0) (see module docstring)."""
    D, I2, J = _integrals(u0, uT, p, gx, gw)
    s = (1.0 / np.cosh(u0)) / sigma0
    k = s ** (p - 2.0) / nu * (sc * np.sqrt(1.0 - rho * rho) * I2 + rho * J)
    d = s ** (p - 1.0) / nu * D
    return k, d


@njit(cache=True)
def _solve_one(k: float, sigma0: float, nu: float, rho: float, p: float, gx: np.ndarray, gw: np.ndarray) -> float:
    """Distance from (0, sigma0) to the line x = k by bisection on the initial angle (|k| decreases to 0 at theta_T)."""
    sc = 1.0 if k > 0.0 else -1.0
    thT = np.arccos(sc * rho)
    uT = np.log(np.tan(0.5 * thT))
    target = abs(k)
    hi = uT
    step = 1.0
    lo = uT - step
    while abs(_strike_offset(lo, uT, sc, sigma0, nu, rho, p, gx, gw)[0]) < target:
        step *= 2.0
        lo = uT - step
        if step > 200.0:
            return np.nan
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        km = _strike_offset(mid, uT, sc, sigma0, nu, rho, p, gx, gw)[0]
        if abs(km) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15 * max(1.0, abs(mid)):
            break
    return _strike_offset(0.5 * (lo + hi), uT, sc, sigma0, nu, rho, p, gx, gw)[1]


@njit(cache=True)
def _solve_many(k: np.ndarray, sigma0: float, nu: float, rho: float, p: float, gx: np.ndarray, gw: np.ndarray) -> np.ndarray:
    out = np.empty(k.shape[0])
    for i in range(k.shape[0]):
        if abs(k[i]) < _ATM_ABS_K:
            out[i] = abs(k[i]) / sigma0
        else:
            out[i] = _solve_one(k[i], sigma0, nu, rho, p, gx, gw)
    return out


def distance_to_strike_line_p_family(sigma0: float, k: float | np.ndarray, nu: float, rho: float, p: float) -> np.ndarray | float:
    """Geodesic distance from (x=0, sigma=sigma0) to the strike line {x = k} in the metric g = a^{-1} of the p-family.

    a = [[sigma^2, rho nu sigma^{p+1}], [rho nu sigma^{p+1}, nu^2 sigma^{2p}]]; k = log(K/F) (beta = 1), scalar or array.
    Conserved p_x = c, transversality p_sigma = 0, terminal vol 1/|c|. For |k| < 1e-10 returns |k|/sigma0.
    """
    assert sigma0 > 0 and nu > 0 and abs(rho) < 1
    scalar = np.ndim(k) == 0
    out = _solve_many(np.atleast_1d(np.asarray(k, float)), float(sigma0), float(nu), float(rho), float(p), _GL_X, _GL_W)
    return float(out[0]) if scalar else out


def geometric_smile_p_family(sigma0: float, k: np.ndarray | float, nu: float, rho: float, p: float) -> np.ndarray:
    """Leading-order geometric smile sigma_BS(k) = |k| / d(k) with d from distance_to_strike_line_p_family.

    The at-the-money limit (|k| < 1e-10) is sigma0 (beta = 1: sigma_BS(0) = sigma0).
    """
    k = np.atleast_1d(np.asarray(k, float))
    d = np.atleast_1d(distance_to_strike_line_p_family(sigma0, k, nu, rho, p))
    atm = np.abs(k) < _ATM_ABS_K
    return np.where(atm, sigma0, np.abs(k) / np.where(atm, 1.0, d))


@dataclass
class Metric2D:
    """Numeric 2-D metric g = a^{-1} with lambdified Christoffel symbols (derived with sympy).

    Attributes: a_fn(x, v) -> (a00, a01, a11); g_fn(x, v) -> (g00, g01, g11) (broadcast over arrays);
    gamma_fn(x, v) -> array Gamma[i][j][k] (3-D, shape (2, 2, 2) for scalar inputs).
    """

    coords: tuple[sp.Symbol, sp.Symbol]
    a_fn: Callable
    g_fn: Callable
    gamma_fn: Callable
    dg_dv_fn: Callable

    @classmethod
    def from_diffusion(cls, a: sp.Matrix, coords: tuple[sp.Symbol, sp.Symbol]) -> "Metric2D":
        """Build the metric g = a^{-1} and its Christoffel symbols from a symbolic diffusion matrix (parameters substituted)."""
        g = metric_from_diffusion(a)
        gam = christoffel_symbols(g, coords)
        a_l = sp.lambdify(coords, [a[0, 0], a[0, 1], a[1, 1]], "numpy")
        g_l = sp.lambdify(coords, [g[0, 0], g[0, 1], g[1, 1]], "numpy")
        dg_l = sp.lambdify(coords, [sp.diff(g[0, 0], coords[1]), sp.diff(g[0, 1], coords[1]), sp.diff(g[1, 1], coords[1])], "numpy")
        gam_l = sp.lambdify(coords, [gam[i][j][k] for i in range(2) for j in range(2) for k in range(2)], "numpy")

        def gamma_fn(x: float, v: float) -> np.ndarray:
            return np.array(gam_l(x, v), float).reshape(2, 2, 2)

        return cls(coords, a_l, g_l, gamma_fn, dg_l)

    def a_matrix(self, q: np.ndarray) -> np.ndarray:
        a00, a01, a11 = self.a_fn(q[0], q[1])
        return np.array([[a00, a01], [a01, a11]], float)

    def g_matrix(self, q: np.ndarray) -> np.ndarray:
        g00, g01, g11 = self.g_fn(q[0], q[1])
        return np.array([[g00, g01], [g01, g11]], float)

    def speed2(self, q: np.ndarray, qd: np.ndarray) -> float:
        """g(qdot, qdot)."""
        return float(qd @ self.g_matrix(q) @ qd)


def heston_metric(rho: float, xi: float) -> Metric2D:
    """Heston metric in (x = log S, v) from the diffusion matrix [[v, rho xi v], [rho xi v, xi^2 v]]."""
    a = sp.Matrix([[V, rho * xi * V], [rho * xi * V, xi**2 * V]])
    return Metric2D.from_diffusion(a, (X, V))


def p_family_metric(nu: float, rho: float, p: float) -> Metric2D:
    """p-family metric in (x, sigma) with numeric parameters."""
    a = sp.Matrix([[SIGMA**2, rho * nu * SIGMA ** (p + 1)], [rho * nu * SIGMA ** (p + 1), nu**2 * SIGMA ** (2 * p)]])
    return Metric2D.from_diffusion(a, (X, SIGMA))


def unit_initial_velocity(metric: Metric2D, q0: np.ndarray, psi: float) -> np.ndarray:
    """Unit-speed (g(qdot,qdot)=1) initial velocity L w, w = (cos psi, sin psi), a(q0) = L L^T."""
    L = np.linalg.cholesky(metric.a_matrix(q0))
    return L @ np.array([np.cos(psi), np.sin(psi)])


def shoot_geodesic(metric: Metric2D, q0: np.ndarray, v0: np.ndarray, s_max: float, events: list[Callable] | None = None,
                   rtol: float = 3e-14, atol: float = 1e-18, t_eval: np.ndarray | None = None):
    """Integrate the geodesic equation qddot^i = -Gamma^i_jk qdot^j qdot^k from (q0, v0) over arclength [0, s_max].

    Uses scipy DOP853 with tolerances (rtol, atol); returns the solve_ivp result with y = (x, v, xdot, vdot).
    """
    def rhs(_: float, y: np.ndarray) -> np.ndarray:
        G = metric.gamma_fn(y[0], y[1])
        acc = -np.einsum("ijk,j,k->i", G, y[2:], y[2:])
        return np.concatenate([y[2:], acc])

    y0 = np.concatenate([np.asarray(q0, float), np.asarray(v0, float)])
    return solve_ivp(rhs, (0.0, s_max), y0, method="DOP853", rtol=rtol, atol=atol, events=events, t_eval=t_eval)


def unit_speed_error(metric: Metric2D, sol) -> float:
    """max |g(qdot, qdot) - 1| along a solution computed by shoot_geodesic."""
    return float(max(abs(metric.speed2(y[:2], y[2:]) - 1.0) for y in sol.y.T))


def _hit_strike_line(metric: Metric2D, q0: np.ndarray, psi: float, k: float, s_max: float, v_floor: float,
                     rtol: float, atol: float) -> tuple[float, float]:
    """Shoot at angle psi until the first crossing of {x = k}; returns (arclength, p_v there) or (nan, nan) if none."""
    def hit(_: float, y: np.ndarray) -> float:
        return y[0] - k

    def floor(_: float, y: np.ndarray) -> float:
        return y[1] - v_floor

    hit.terminal, floor.terminal = True, True
    sol = shoot_geodesic(metric, q0, unit_initial_velocity(metric, q0, psi), s_max, [hit, floor], rtol, atol)
    if sol.t_events[0].size == 0:
        return np.nan, np.nan
    y = sol.y_events[0][0]
    return float(sol.t_events[0][0]), float((metric.g_matrix(y[:2]) @ y[2:])[1])


def geodesic_distance_general(metric: Metric2D, q0: np.ndarray, k: float, s_max: float = 10.0, n_scan: int = 72,
                              v_floor_rel: float = 1e-6, rtol: float = 3e-14, atol: float = 1e-18) -> float:
    """Distance from q0 = (x0, v0) to the line {x = k} by Hamiltonian-free shooting on the initial direction.

    The strike line is reached orthogonally iff the momentum component p_v = (g qdot)_v vanishes there
    (transversality). The initial angle psi is scanned on n_scan angles, sign changes of p_v among geodesics
    that hit the line are refined with Brent's method, and the shortest root is returned. Geodesics may be
    non-monotone in x. Fails (assertion) if no orthogonal geodesic is found.
    """
    q0 = np.asarray(q0, float)
    assert abs(k - q0[0]) > 0
    v_floor = v_floor_rel * q0[1]
    psis = np.linspace(-np.pi, np.pi, n_scan, endpoint=False)
    res = np.array([_hit_strike_line(metric, q0, p_, k, s_max, v_floor, rtol, atol) for p_ in psis])
    best = np.inf
    for i in range(n_scan):
        j = (i + 1) % n_scan
        r0, r1 = res[i, 1], res[j, 1]
        if np.isnan(r0) or np.isnan(r1) or r0 * r1 > 0:
            continue
        hi = psis[j] if j else np.pi
        root = brentq(lambda t: _hit_strike_line(metric, q0, t, k, s_max, v_floor, rtol, atol)[1], psis[i], hi, xtol=1e-14, rtol=1e-14)
        best = min(best, _hit_strike_line(metric, q0, root, k, s_max, v_floor, rtol, atol)[0])
    assert np.isfinite(best), "no orthogonal geodesic reaches the strike line"
    return float(best)


def discretised_length_distance(metric: Metric2D, q0: np.ndarray, k: float, n_steps: int = 200) -> float:
    """Distance to {x = k} as the minimum of the discretised path length over paths monotone in x.

    The path has x_i = x0 + (k - x0) i/n on a uniform grid and free v_1..v_n (v = exp(w), w optimised by L-BFGS-B with
    the analytic gradient); segment length sqrt(g(q_mid)(dq, dq)) with the metric at the segment midpoint.
    """
    q0 = np.asarray(q0, float)
    xs = np.linspace(q0[0], k, n_steps + 1)
    dx = np.diff(xs)
    xm = 0.5 * (xs[1:] + xs[:-1])

    def length_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        vs = np.concatenate([[q0[1]], np.exp(w)])
        dv = np.diff(vs)
        vm = 0.5 * (vs[1:] + vs[:-1])
        g00, g01, g11 = (np.broadcast_to(c, dx.shape) for c in metric.g_fn(xm, vm))
        h00, h01, h11 = (np.broadcast_to(c, dx.shape) for c in metric.dg_dv_fn(xm, vm))
        ell = np.sqrt(g00 * dx**2 + 2 * g01 * dx * dv + g11 * dv**2)
        common = 0.5 * h00 * dx**2 + h01 * dx * dv + 0.5 * h11 * dv**2
        dq_hi = 0.5 * common + g01 * dx + g11 * dv
        dq_lo = 0.5 * common - g01 * dx - g11 * dv
        grad = dq_hi / ell
        grad[:-1] += dq_lo[1:] / ell[1:]
        return float(ell.sum()), grad * np.exp(w)

    res = minimize(length_and_grad, np.full(n_steps, np.log(q0[1])), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000, "maxfun": 20000})
    return float(res.fun)
