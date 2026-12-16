"""Hyperbolic geometry of the SABR family: whitened chart, hypercycles, Hagan's x-function, smiles.

Conventions (paper Sec. 2-4). The SABR diffusion dF = sigma F^beta dW1, dsigma = nu sigma dW2,
d<W1,W2> = rho dt has, in the chart xi = (x - rho sigma/nu)/sqrt(1-rho^2), eta = sigma/nu with
x = F^(1-beta)/(1-beta), the metric ds^2 = (dxi^2 + deta^2)/(nu^2 eta^2) (Eq. 5): the upper half
plane with curvature -nu^2. Functions below return distances in this nu-scaled metric,
d = d_unit / nu, unless their name or docstring says "unit".
"""

import numpy as np
from scipy.optimize import minimize_scalar

Array = np.ndarray | float

_ATM_LOG_MONEYNESS = 1e-8


def poincare_distance(xi1: Array, eta1: Array, xi2: Array, eta2: Array, nu: float = 1.0) -> np.ndarray:
    """Upper half-plane distance in the metric (dxi^2+deta^2)/(nu^2 eta^2), i.e. d_unit/nu.

    cosh(d_unit) = 1 + (dxi^2 + deta^2)/(2 eta1 eta2), evaluated as
    d_unit = 2 arcsinh(sqrt(dxi^2+deta^2)/(2 sqrt(eta1 eta2))) for accuracy at small distances.
    """
    xi1, eta1, xi2, eta2 = (np.asarray(v, float) for v in (xi1, eta1, xi2, eta2))
    q = np.hypot(xi2 - xi1, eta2 - eta1) / (2.0 * np.sqrt(eta1 * eta2))
    return 2.0 * np.arcsinh(q) / nu


def cev_coordinate(F: Array, beta: float) -> np.ndarray:
    """CEV-flattening coordinate x = F^(1-beta)/(1-beta); log F at beta = 1."""
    F = np.asarray(F, float)
    return np.log(F) if beta == 1.0 else F ** (1.0 - beta) / (1.0 - beta)


def cev_inverse(x: Array, beta: float) -> np.ndarray:
    """Inverse of cev_coordinate: F = ((1-beta) x)^(1/(1-beta)); exp(x) at beta = 1."""
    x = np.asarray(x, float)
    return np.exp(x) if beta == 1.0 else ((1.0 - beta) * x) ** (1.0 / (1.0 - beta))


def whiten(x: Array, sigma: Array, nu: float, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Whitened chart (xi, eta) = ((x - rho sigma/nu)/sqrt(1-rho^2), sigma/nu) (Eq. 5)."""
    x, sigma = np.asarray(x, float), np.asarray(sigma, float)
    return (x - rho * sigma / nu) / np.sqrt(1.0 - rho**2), sigma / nu


def strike_line_xi(eta: Array, x_K: float, rho: float) -> np.ndarray:
    """Strike line L_K in the whitened chart: xi(eta) = (x_K - rho eta)/sqrt(1-rho^2) (Eq. 7).

    With eta = sigma/nu the line is independent of nu: rho sigma/nu = rho eta.
    """
    return (x_K - rho * np.asarray(eta, float)) / np.sqrt(1.0 - rho**2)


def distance_to_vertical_geodesic(xi: Array, eta: Array, c: float) -> np.ndarray:
    """Unit-curvature distance from (xi, eta) to the geodesic {xi = c}: sinh d = |xi-c|/eta (Lemma 1)."""
    return np.arcsinh(np.abs(np.asarray(xi, float) - c) / np.asarray(eta, float))


def lemma1_numeric(xi: float, eta: float, c: float) -> tuple[float, float]:
    """Minimise cosh d(t) = 1 + ((xi-c)^2 + (eta-t)^2)/(2 eta t) over t > 0 (Lemma 1).

    Returns (d_unit, t_star); the minimiser is t* = sqrt((xi-c)^2 + eta^2).
    """
    def cosh_d(s: float) -> float:
        t = np.exp(s)
        return 1.0 + ((xi - c) ** 2 + (eta - t) ** 2) / (2.0 * eta * t)

    t0 = np.hypot(xi - c, eta)
    res = minimize_scalar(cosh_d, bracket=(np.log(t0) - 1.0, np.log(t0), np.log(t0) + 1.0),
                          method="brent", tol=1e-12)
    return float(np.arccosh(res.fun)), float(np.exp(res.x))


def x_hagan(z: Array, rho: float) -> np.ndarray:
    """Hagan's x-function log((sqrt(1 - 2 rho z + z^2) - rho + z)/(1 - rho))."""
    z = np.asarray(z, float)
    return np.log((np.sqrt(1.0 - 2.0 * rho * z + z**2) - rho + z) / (1.0 - rho))


def x_hagan_decomposed(z: Array, rho: float) -> np.ndarray:
    """Proposition 3: x_H(z) = arcsinh((z - rho)/sqrt(1-rho^2)) + artanh(rho)."""
    z = np.asarray(z, float)
    return np.arcsinh((z - rho) / np.sqrt(1.0 - rho**2)) + np.arctanh(rho)


def cev_arc_length(F: Array, K: Array, beta: float) -> np.ndarray:
    """Exact CEV arc length x_F - x_K = (FK)^(omega/2) sinh(omega L/2)/(omega/2), L = log(F/K) (Eq. 15).

    omega = 1 - beta; the beta -> 1 limit is L. Signed: positive for F > K, equal to
    cev_coordinate(F) - cev_coordinate(K), so z = (nu/alpha) * cev_arc_length.
    """
    F, K = np.asarray(F, float), np.asarray(K, float)
    L = np.log(F / K)
    omega = 1.0 - beta
    if omega == 0.0:
        return L
    return (F * K) ** (omega / 2.0) * np.sinh(omega * L / 2.0) / (omega / 2.0)


def cev_arc_length_truncated(F: Array, K: Array, beta: float) -> np.ndarray:
    """Hagan's truncated series (FK)^(omega/2) L (1 + omega^2 L^2/24 + omega^4 L^4/1920).

    The coefficients 1/24 and 1/1920 are the first sinh-series terms of cev_arc_length (same sign).
    """
    F, K = np.asarray(F, float), np.asarray(K, float)
    L = np.log(F / K)
    omega = 1.0 - beta
    return (F * K) ** (omega / 2.0) * L * (1.0 + omega**2 * L**2 / 24.0 + omega**4 * L**4 / 1920.0)


def cev_arc_length_leading(F: Array, K: Array, beta: float) -> np.ndarray:
    """Leading term (FK)^(omega/2) L, the argument of Hagan's z (no series correction)."""
    F, K = np.asarray(F, float), np.asarray(K, float)
    return (F * K) ** ((1.0 - beta) / 2.0) * np.log(F / K)


def sabr_distance_x(x_F: Array, alpha: Array, x_K: Array, nu: float, rho: float) -> np.ndarray:
    """Exact geodesic distance (nu-scaled) from state (x_F, alpha) to the strike line x = x_K: |x_H(z)|/nu.

    z = (nu/alpha)(x_F - x_K) (Eq. 12-13); sigma*/alpha = sqrt(1 - 2 rho z + z^2).
    """
    z = (nu / np.asarray(alpha, float)) * (np.asarray(x_F, float) - np.asarray(x_K, float))
    return np.abs(x_hagan(z, rho)) / nu


def sabr_distance(F: Array, alpha: Array, K: Array, beta: float, nu: float, rho: float) -> np.ndarray:
    """Exact geodesic distance d = |x_H(z)|/nu from state (F, alpha) to the strike line K (Eq. 13)."""
    return sabr_distance_x(cev_coordinate(F, beta), alpha, cev_coordinate(K, beta), nu, rho)


def sabr_distance_numeric(F: float, alpha: float, K: float, beta: float, nu: float, rho: float,
                          return_sigma: bool = False) -> float | tuple[float, float]:
    """Cross-check of sabr_distance: minimise the distance to (x_K, sigma) over the terminal vol sigma.

    The minimiser satisfies sigma* = sqrt(alpha^2 + 2 rho alpha nu u + nu^2 u^2), u = x_K - x_F.
    Returns d, or (d, sigma_opt) with return_sigma=True.
    """
    x_F, x_K = float(cev_coordinate(F, beta)), float(cev_coordinate(K, beta))
    xi1, eta1 = whiten(x_F, alpha, nu, rho)

    def dist(log_sigma: float) -> float:
        xi2, eta2 = whiten(x_K, np.exp(log_sigma), nu, rho)
        return float(poincare_distance(xi1, eta1, xi2, eta2, nu))

    u = x_K - x_F
    s_star = np.sqrt(alpha**2 + 2.0 * rho * alpha * nu * u + nu**2 * u**2)
    res = minimize_scalar(dist, bracket=(np.log(s_star) - 0.5, np.log(s_star), np.log(s_star) + 0.5),
                          method="brent", tol=1e-12)
    return (float(res.fun), float(np.exp(res.x))) if return_sigma else float(res.fun)


def optimal_terminal_vol(F: float, alpha: float, K: float, beta: float, nu: float, rho: float) -> float:
    """Stationary terminal volatility sigma* = alpha sqrt(1 - 2 rho z + z^2) (Eq. 12)."""
    z = (nu / alpha) * float(cev_arc_length(F, K, beta))
    return float(alpha * np.sqrt(1.0 - 2.0 * rho * z + z**2))


def geometric_smile(F: Array, K: Array, alpha: Array, beta: float, nu: float, rho: float) -> np.ndarray:
    """Leading-order geometric smile sigma_BS = |log(F/K)|/d (d from sabr_distance).

    For |log(F/K)| < 1e-8 the at-the-money limit alpha F^(beta-1) is returned.
    """
    F, K, alpha = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float), np.asarray(alpha, float))
    L = np.abs(np.log(F / K))
    atm = L < _ATM_LOG_MONEYNESS
    d = sabr_distance(F, alpha, np.where(atm, F * 2.0, K), beta, nu, rho)
    return np.where(atm, alpha * F ** (beta - 1.0), L / d)


def hagan_smile(F: Array, K: Array, alpha: Array, beta: float, nu: float, rho: float,
                prefactor: str = "truncated", z_source: str = "leading") -> np.ndarray:
    """Hagan's leading-order lognormal smile alpha (FK)^(-omega/2) P(L) z/x_H(z) with selectable ingredients.

    prefactor: 'truncated' -> 1/(1 + omega^2 L^2/24 + omega^4 L^4/1920); 'exact' -> (omega L/2)/sinh(omega L/2).
    z_source: argument of x_H, z = (nu/alpha) u with u = 'leading' (FK)^(omega/2) L (Hagan),
    'truncated' (series with 1/24, 1/1920 terms) or 'exact' (Eq. 15 arc length).
    prefactor='exact', z_source='exact' coincides with geometric_smile away from the money.
    """
    F, K, alpha = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float), np.asarray(alpha, float))
    L = np.log(F / K)
    omega = 1.0 - beta
    u = {"leading": cev_arc_length_leading, "truncated": cev_arc_length_truncated,
         "exact": cev_arc_length}[z_source](F, K, beta)
    z = (nu / alpha) * u
    atm = np.abs(z) < 1e-9
    zs = np.where(atm, 1.0, z)
    ratio = np.where(atm, 1.0, zs / x_hagan(zs, rho))
    if prefactor == "truncated":
        pre = 1.0 / (1.0 + omega**2 * L**2 / 24.0 + omega**4 * L**4 / 1920.0)
    elif prefactor == "exact":
        y = omega * L / 2.0
        pre = np.where(np.abs(y) < 1e-8, 1.0, y / np.where(y == 0.0, 1.0, np.sinh(y)))
    else:
        raise ValueError(f"unknown prefactor {prefactor!r}")
    return alpha * (F * K) ** (-omega / 2.0) * pre * ratio
