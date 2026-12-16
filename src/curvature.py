"""Symbolic curvature of the metrics g = a^{-1} induced by a diffusion matrix a (paper Sec. 9, eq. (22), Prop. 8).

Conventions: a is the covariance (diffusion) matrix of the state process in the chosen coordinates, the Riemannian
metric is its inverse, Gamma^i_jk are the Christoffel symbols of g, Ricci R_jk = R^i_jik, scalar curvature
R = g^jk R_jk and the Gauss curvature of a surface is K = R/2 (sphere: K > 0, hyperbolic plane: K < 0).
"""

from __future__ import annotations

import numpy as np
import sympy as sp

X, SIGMA, V, F, S = sp.symbols("x sigma v F S", positive=True)
NU, XI = sp.symbols("nu xi", positive=True)
RHO, P, BETA = sp.symbols("rho p beta", real=True)


def metric_from_diffusion(a: sp.Matrix) -> sp.Matrix:
    """Riemannian metric g = a^{-1} (simplified) of a 2x2 diffusion matrix."""
    return sp.simplify(a.inv())


def christoffel_symbols(g: sp.Matrix, coords: tuple[sp.Symbol, ...]) -> list[list[list[sp.Expr]]]:
    """Christoffel symbols Gamma[i][j][k] = 1/2 g^{il}(d_j g_lk + d_k g_lj - d_l g_jk), simplified."""
    n = len(coords)
    ginv = g.inv()
    return [[[sp.simplify(sum(ginv[i, l] * (sp.diff(g[l, k], coords[j]) + sp.diff(g[l, j], coords[k])
                                          - sp.diff(g[j, k], coords[l])) for l in range(n)) / 2)
              for k in range(n)] for j in range(n)] for i in range(n)]


def ricci_tensor(g: sp.Matrix, coords: tuple[sp.Symbol, ...]) -> sp.Matrix:
    """Ricci tensor R_jk = d_i Gamma^i_jk - d_k Gamma^i_ji + Gamma^i_il Gamma^l_jk - Gamma^i_kl Gamma^l_ji."""
    n = len(coords)
    G = christoffel_symbols(g, coords)
    R = sp.zeros(n, n)
    for j in range(n):
        for k in range(n):
            R[j, k] = sp.simplify(sum(
                sp.diff(G[i][j][k], coords[i]) - sp.diff(G[i][j][i], coords[k])
                + sum(G[i][i][l] * G[l][j][k] - G[i][k][l] * G[l][j][i] for l in range(n))
                for i in range(n)))
    return R


def scalar_curvature(g: sp.Matrix, coords: tuple[sp.Symbol, ...]) -> sp.Expr:
    """Ricci scalar R = g^{jk} R_jk."""
    ginv = g.inv()
    Ric = ricci_tensor(g, coords)
    return sp.simplify(sum(ginv[j, k] * Ric[j, k] for j in range(len(coords)) for k in range(len(coords))))


def gauss_curvature(g: sp.Matrix, coords: tuple[sp.Symbol, ...]) -> sp.Expr:
    """Gauss curvature K = R/2 of a 2-D metric."""
    assert len(coords) == 2
    return sp.simplify(scalar_curvature(g, coords) / 2)


def p_family_diffusion(beta: sp.Expr | None = None) -> tuple[sp.Matrix, tuple[sp.Symbol, ...]]:
    """Diffusion matrix of dF = sigma F^beta dW1, dsigma = nu sigma^p dW2 (corr rho).

    beta=None: chart (x, sigma) with x = F^{1-beta}/(1-beta), where dx has unit-sigma diffusion (independent of beta).
    Otherwise: chart (F, sigma) with the given beta (symbol or number).
    """
    if beta is None:
        a = sp.Matrix([[SIGMA**2, RHO * NU * SIGMA ** (P + 1)], [RHO * NU * SIGMA ** (P + 1), NU**2 * SIGMA ** (2 * P)]])
        return a, (X, SIGMA)
    a = sp.Matrix([[SIGMA**2 * F ** (2 * beta), RHO * NU * SIGMA ** (P + 1) * F**beta],
                   [RHO * NU * SIGMA ** (P + 1) * F**beta, NU**2 * SIGMA ** (2 * P)]])
    return a, (F, SIGMA)


def p_family_curvature_symbolic(beta: sp.Expr | None = None) -> sp.Expr:
    """Gauss curvature of the p-family metric derived symbolically; equals nu^2 (p-2) sigma^{2(p-1)} (eq. 22)."""
    a, coords = p_family_diffusion(beta)
    return gauss_curvature(metric_from_diffusion(a), coords)


def p_family_curvature(sigma: np.ndarray | float, nu: float, p: float) -> np.ndarray | float:
    """K(sigma; p, nu) = nu^2 (p-2) sigma^{2(p-1)} (eq. 22); independent of beta and rho."""
    return nu**2 * (p - 2.0) * np.asarray(sigma, float) ** (2.0 * (p - 1.0))


def constant_curvature_exponents() -> list[sp.Expr]:
    """Values of p for which K(sigma; p, nu) is constant in sigma on an open interval (Prop. 8).

    dK/dsigma = 2 nu^2 (p-2)(p-1) sigma^{2p-3} vanishes identically iff (p-1)(p-2) = 0: p = 1 (K = -nu^2) or p = 2 (K = 0).
    """
    K = NU**2 * (P - 2) * SIGMA ** (2 * (P - 1))
    prefactor = sp.simplify(sp.diff(K, SIGMA) / SIGMA ** (2 * P - 3))
    return sorted(sp.solve(prefactor, P))


def heston_diffusion(chart: str = "xv") -> tuple[sp.Matrix, tuple[sp.Symbol, ...]]:
    """Heston diffusion matrix in (x = log S, v) or (S, v): [[v, rho xi v], [rho xi v, xi^2 v]] (times S^2 in the S chart)."""
    if chart == "xv":
        return sp.Matrix([[V, RHO * XI * V], [RHO * XI * V, XI**2 * V]]), (X, V)
    assert chart == "Sv"
    return sp.Matrix([[V * S**2, RHO * XI * V * S], [RHO * XI * V * S, XI**2 * V]]), (S, V)


def heston_curvature_symbolic(chart: str = "xv") -> sp.Expr:
    """Gauss curvature of the Heston metric; equals -xi^2/(2v), independent of rho and of the chart."""
    a, coords = heston_diffusion(chart)
    return gauss_curvature(metric_from_diffusion(a), coords)


def heston_curvature(v: np.ndarray | float, xi: float) -> np.ndarray | float:
    """K = -xi^2/(2 v)."""
    return -xi**2 / (2.0 * np.asarray(v, float))


# Brioschi formula with high-order central differences: independent numerical check of the symbolic curvature.
_D1 = {4: (np.array([1, -8, 0, 8, -1], np.longdouble) / 12), 8: (np.array([3, -32, 168, -672, 0, 672, -168, 32, -3], np.longdouble) / 840)}
_D2 = {4: (np.array([-1, 16, -30, 16, -1], np.longdouble) / 12),
       8: (np.array([-9, 128, -1008, 8064, -14350, 8064, -1008, 128, -9], np.longdouble) / 5040)}


def _stencil_derivs(f, q: np.ndarray, h: tuple[float, float], order: int = 8) -> dict[str, np.generic]:
    """First and second partial derivatives of a scalar function f(q) at q by central stencils of the given order."""
    r = order // 2
    offs = np.arange(-r, r + 1).astype(np.longdouble)
    out = {}
    for i, name in enumerate("uv"):
        e = np.eye(2, dtype=np.longdouble)[i] * h[i]
        vals = np.array([f(q + m * e) for m in offs])
        out[f"{name}"] = _D1[order] @ vals / h[i]
        out[f"{name}{name}"] = _D2[order] @ vals / h[i] ** 2
    ev = np.array([f(q + m * np.eye(2, dtype=np.longdouble)[0] * h[0] + n * np.eye(2, dtype=np.longdouble)[1] * h[1]) for m in offs for n in offs]).reshape(len(offs), len(offs))
    out["uv"] = _D1[order] @ ev @ _D1[order] / (h[0] * h[1])
    return out


def _det3(m: np.ndarray) -> np.generic:
    """Determinant of a 3x3 array by cofactor expansion (keeps extended precision, unlike numpy.linalg)."""
    return (m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]) - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
            + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]))


def gauss_curvature_fd(metric, q: np.ndarray, h: tuple[float, float], order: int = 8) -> float:
    """Gauss curvature at q from the Brioschi formula, derivatives of E=g_00, F=g_01, G=g_11 by central differences.

    metric: callable q -> 2x2 numpy array (the metric g, not the diffusion matrix); it is evaluated in extended
    (long double) precision to push the round-off of the second differences below the truncation error.
    """
    q = np.asarray(q, np.longdouble)
    h = tuple(np.longdouble(x) for x in h)
    dE = _stencil_derivs(lambda z: metric(z)[0, 0], q, h, order)
    dF = _stencil_derivs(lambda z: metric(z)[0, 1], q, h, order)
    dG = _stencil_derivs(lambda z: metric(z)[1, 1], q, h, order)
    g = metric(q)
    E, Fm, G = g[0, 0], g[0, 1], g[1, 1]
    M1 = np.array([[-0.5 * dE["vv"] + dF["uv"] - 0.5 * dG["uu"], 0.5 * dE["u"], dF["u"] - 0.5 * dE["v"]],
                   [dF["v"] - 0.5 * dG["u"], E, Fm],
                   [0.5 * dG["v"], Fm, G]])
    M2 = np.array([[0.0, 0.5 * dE["v"], 0.5 * dG["u"]],
                   [0.5 * dE["v"], E, Fm],
                   [0.5 * dG["u"], Fm, G]])
    return float((_det3(M1) - _det3(M2)) / (E * G - Fm**2) ** 2)


def p_family_metric_numeric(nu: float, rho: float, p: float):
    """Callable q=(x, sigma) -> numeric metric g = a^{-1} of the p-family in the (x, sigma) chart."""
    def metric(q: np.ndarray) -> np.ndarray:
        s = q[1]
        one = np.ones_like(s)
        off = -rho * one / (nu * s ** (p + 1))
        return np.array([[one / s**2, off], [off, one / (nu**2 * s ** (2 * p))]]) / (1.0 - rho**2)
    return metric
