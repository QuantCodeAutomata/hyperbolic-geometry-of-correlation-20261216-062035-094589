"""SABR calibration tools: smile deviation metrics, soft-direction walks, beta profiling, and optimisers.

Parameter convention: theta = (alpha, beta, nu, rho). Smile deviations are vega-weighted RMS values in bp
(1 bp = 1e-4 of Black volatility) against a reference smile.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from src.sabr import complex_step_jacobian, hagan_implied_vol, smile_fun

BP = 1e-4


def smile(theta: np.ndarray, F: float, K: np.ndarray, T: float, time_correction: bool = True) -> np.ndarray:
    """Hagan implied vols at strikes K for theta = (alpha, beta, nu, rho)."""
    return hagan_implied_vol(K, F, T, *theta, include_time_correction=time_correction)


def weighted_rms_bp(vols: np.ndarray, ref_vols: np.ndarray, weights: np.ndarray) -> float:
    """sqrt(sum_k w_k (vol_k - ref_k)^2) in bp (weights sum to 1)."""
    return float(np.sqrt(np.sum(weights * (vols - ref_vols) ** 2)) / BP)


def in_domain(theta: np.ndarray, rho_bound: float) -> bool:
    """Admissible SABR parameters: alpha > 0, beta in [0, 1], nu > 0, |rho| < rho_bound."""
    a, b, n, r = theta
    return bool(np.all(np.isfinite(theta)) and a > 0 and 0.0 <= b <= 1.0 and n > 0 and abs(r) < rho_bound)


def walk_limit(theta0: np.ndarray, v: np.ndarray, sign: float, rho_bound: float) -> float:
    """Largest t >= 0 such that theta0 + sign * t * v stays admissible (bisection on a bracket)."""
    d = sign * v
    lo, hi = 0.0, 1.0
    while in_domain(theta0 + hi * d, rho_bound) and hi < 1e3:
        lo, hi = hi, hi * 2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if in_domain(theta0 + mid * d, rho_bound) else (lo, mid)
    return lo


@dataclass
class WalkResult:
    """Outcome of a walk along a direction until a smile-deviation target is reached."""

    t: float
    beta: float
    deviation_bp: float
    reached: bool


def walk_to_deviation(
    theta0: np.ndarray,
    v: np.ndarray,
    sign: float,
    target_bp: float,
    F: float,
    K: np.ndarray,
    T: float,
    weights: np.ndarray,
    rho_bound: float,
    time_correction: bool = True,
) -> WalkResult:
    """Bisection in t for the weighted RMS deviation of theta0 + sign*t*v to reach target_bp.

    If the deviation stays below target up to the admissibility limit, the limit point is returned with reached=False.
    """
    ref = smile(theta0, F, K, T, time_correction)

    def dev(t: float) -> float:
        return weighted_rms_bp(smile(theta0 + sign * t * v, F, K, T, time_correction), ref, weights)

    t_max = walk_limit(theta0, v, sign, rho_bound)
    if dev(t_max) < target_bp:
        return WalkResult(t_max, float((theta0 + sign * t_max * v)[1]), dev(t_max), False)
    lo, hi = 0.0, t_max
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dev(mid) < target_bp else (lo, mid)
    t = 0.5 * (lo + hi)
    return WalkResult(t, float((theta0 + sign * t * v)[1]), dev(t), True)


def fit_fixed_beta(
    beta: float,
    ref_vols: np.ndarray,
    F: float,
    K: np.ndarray,
    T: float,
    weights: np.ndarray,
    start: np.ndarray,
    rho_bound: float,
    time_correction: bool = True,
) -> tuple[np.ndarray, float]:
    """Re-optimise (alpha, nu, rho) at fixed beta against ref_vols; returns (params(alpha,nu,rho), min wRMS in bp)."""
    sw = np.sqrt(weights)

    def res(p: np.ndarray) -> np.ndarray:
        return sw * (hagan_implied_vol(K, F, T, p[0], beta, p[1], p[2], time_correction) - ref_vols) / BP

    sol = least_squares(
        res,
        start,
        bounds=([1e-6, 1e-6, -rho_bound], [10.0, 10.0, rho_bound]),
        x_scale=[0.1, 0.5, 0.5],
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-14,
        max_nfev=2000,
    )
    return sol.x, float(np.sqrt(2.0 * sol.cost))


def profile_beta_curve(
    theta0: np.ndarray,
    betas: np.ndarray,
    F: float,
    K: np.ndarray,
    T: float,
    weights: np.ndarray,
    rho_bound: float,
    time_correction: bool = True,
) -> np.ndarray:
    """Profile curve: min weighted RMS (bp) over (alpha, nu, rho) for each beta in the ascending grid.

    Continuation from beta0 = theta0[1] outwards in both directions, starting from (alpha0, nu0, rho0).
    """
    ref = smile(theta0, F, K, T, time_correction)
    i0 = int(np.argmin(np.abs(betas - theta0[1])))
    start0 = np.array([theta0[0], theta0[2], theta0[3]])
    out = np.empty(betas.size)
    for order in (range(i0, betas.size), range(i0 - 1, -1, -1)):
        start = start0
        for i in order:
            start, out[i] = fit_fixed_beta(betas[i], ref, F, K, T, weights, start, rho_bound, time_correction)
    return out


def beta_range_within(betas: np.ndarray, curve: np.ndarray, tol_bp: float) -> tuple[float, float]:
    """Connected beta interval around the profile minimum where curve <= tol (linear interpolation at the crossings)."""
    i0 = int(np.argmin(curve))
    assert curve[i0] <= tol_bp, "profile minimum already exceeds the tolerance"
    lo_i = i0
    while lo_i > 0 and curve[lo_i - 1] <= tol_bp:
        lo_i -= 1
    hi_i = i0
    while hi_i < betas.size - 1 and curve[hi_i + 1] <= tol_bp:
        hi_i += 1
    lo = betas[0] if lo_i == 0 else _cross(betas[lo_i - 1], curve[lo_i - 1], betas[lo_i], curve[lo_i], tol_bp)
    hi = (
        betas[-1]
        if hi_i == betas.size - 1
        else _cross(betas[hi_i], curve[hi_i], betas[hi_i + 1], curve[hi_i + 1], tol_bp)
    )
    return float(lo), float(hi)


def _cross(x0: float, y0: float, x1: float, y1: float, y: float) -> float:
    return x0 + (y - y0) * (x1 - x0) / (y1 - y0)


# ------------------------------------------------------------------ optimisers (experiment 7)


class Chart:
    """Coordinate chart phi -> theta with Jacobian C = dtheta/dphi (diagonal charts)."""

    def __init__(self, name: str) -> None:
        assert name in ("native", "log_artanh")
        self.name = name

    def to_theta(self, phi: np.ndarray) -> np.ndarray:
        """Map chart coordinates to (alpha, beta, nu, rho)."""
        if self.name == "native":
            return phi.copy()
        with np.errstate(over="ignore"):  # trial steps of the line search may overflow; loss() rejects them
            return np.array([phi[0], phi[1], np.exp(phi[2]), np.tanh(phi[3])])

    def from_theta(self, theta: np.ndarray) -> np.ndarray:
        """Map (alpha, beta, nu, rho) to chart coordinates (alpha, beta, log nu, artanh rho)."""
        if self.name == "native":
            return theta.copy()
        return np.array([theta[0], theta[1], np.log(theta[2]), np.arctanh(theta[3])])

    def jac(self, theta: np.ndarray) -> np.ndarray:
        """C = dtheta/dphi = diag(1, 1, nu, 1 - rho^2) for the log/artanh chart."""
        if self.name == "native":
            return np.eye(4)
        return np.diag([1.0, 1.0, theta[2], 1.0 - theta[3] ** 2])


class SmileLoss:
    """L(theta) = 1/2 sum_k w_k r_k^2 with r_k = (sigma_k(theta) - obs_k) in bp; Gauss-Newton metric G = J' W J."""

    def __init__(
        self,
        F: float,
        K: np.ndarray,
        T: float,
        obs: np.ndarray,
        weights: np.ndarray,
        rho_bound: float,
        time_correction: bool = True,
    ) -> None:
        self.F, self.K, self.T, self.obs, self.w = F, np.asarray(K, float), T, obs, weights
        self.rho_bound, self.tc = rho_bound, time_correction
        self._fun = smile_fun(F, self.K, T, time_correction)
        self.n_loss = 0
        self.n_jac = 0

    def residual(self, theta: np.ndarray) -> np.ndarray:
        """Residual vector in bp."""
        return (np.real(self._fun(theta)) - self.obs) / BP

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        """d residual / d theta (bp per unit parameter), complex-step."""
        return complex_step_jacobian(self._fun, theta) / BP

    def loss(self, theta: np.ndarray) -> float:
        """Loss value; +inf outside the admissible domain."""
        if not in_domain(theta, self.rho_bound):
            return float("inf")
        self.n_loss += 1
        r = self.residual(theta)
        return float(0.5 * np.sum(self.w * r * r))

    def grad_metric(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(gradient, Gauss-Newton metric) in theta coordinates."""
        self.n_jac += 1
        J = self.jacobian(theta)
        r = self.residual(theta)
        return J.T @ (self.w * r), J.T @ (self.w[:, None] * J)


@dataclass
class OptResult:
    """Result of an optimisation run."""

    theta: np.ndarray
    loss: float
    iterations: int
    n_loss_evals: int
    converged: bool
    history: tuple[float, ...] = ()


def descend(
    loss: SmileLoss,
    theta_start: np.ndarray,
    chart: Chart,
    method: str,
    damping: float = 0.0,
    ftol: float = 1e-10,
    max_iter: int = 20000,
    c1: float = 1e-4,
    shrink: float = 0.5,
    max_backtracks: int = 60,
) -> OptResult:
    """Gradient ('gradient') or damped natural-gradient ('natural') descent in the given chart.

    Direction in chart coordinates phi: gradient -g_phi, natural -(G_phi + damping*I)^{-1} g_phi,
    with g_phi = C' g, G_phi = C' G C. Armijo backtracking line search (first trial step 1 for the natural gradient,
    twice the previous accepted step for the gradient). Stops when the relative loss decrease falls below ftol.
    """
    assert method in ("gradient", "natural")
    phi = chart.from_theta(theta_start)
    loss.n_loss = 0
    cur = loss.loss(chart.to_theta(phi))
    hist = [cur]
    step = 1.0
    for it in range(1, max_iter + 1):
        theta = chart.to_theta(phi)
        g, G = loss.grad_metric(theta)
        C = chart.jac(theta)
        g_phi, G_phi = C.T @ g, C.T @ G @ C
        d = -g_phi if method == "gradient" else -np.linalg.solve(G_phi + damping * np.eye(4), g_phi)
        slope = float(g_phi @ d)
        t = min(2.0 * step, 1e12) if method == "gradient" else 1.0
        for _ in range(max_backtracks):
            new = loss.loss(chart.to_theta(phi + t * d))
            if new <= cur + c1 * t * slope:
                break
            t *= shrink
        else:
            return OptResult(chart.to_theta(phi), cur, it, loss.n_loss, False, tuple(hist))
        phi, step = phi + t * d, t
        decrease, cur = cur - new, new
        hist.append(cur)
        if decrease <= ftol * cur:
            return OptResult(chart.to_theta(phi), cur, it, loss.n_loss, True, tuple(hist))
    return OptResult(chart.to_theta(phi), cur, max_iter, loss.n_loss, False, tuple(hist))


def levenberg_marquardt(
    loss: SmileLoss,
    theta_start: np.ndarray,
    chart: Chart,
    ftol: float = 1e-10,
    xtol: float = 1e-10,
    gtol: float = 1e-10,
) -> OptResult:
    """scipy MINPACK Levenberg-Marquardt (method='lm') in the given chart; iterations = Jacobian evaluations."""
    sw = np.sqrt(loss.w)

    def res(phi: np.ndarray) -> np.ndarray:
        return sw * loss.residual(chart.to_theta(phi))

    def jac(phi: np.ndarray) -> np.ndarray:
        th = chart.to_theta(phi)
        return sw[:, None] * (loss.jacobian(th) @ chart.jac(th))

    sol = least_squares(res, chart.from_theta(theta_start), jac=jac, method="lm", ftol=ftol, xtol=xtol, gtol=gtol)
    return OptResult(chart.to_theta(sol.x), float(sol.cost), int(sol.njev), int(sol.nfev), bool(sol.success))


def direction_theta(g: np.ndarray, G: np.ndarray, chart: Chart, theta: np.ndarray, method: str) -> np.ndarray:
    """Descent direction computed in chart coordinates and pushed forward to theta (undamped natural gradient)."""
    C = chart.jac(theta)
    g_phi = C.T @ g
    if method == "gradient":
        return C @ (-g_phi)
    return C @ np.linalg.solve(C.T @ G @ C, -g_phi)
