"""Monte Carlo for the lognormal (beta = 1) SABR model: conditional pricing and conditioned path averages.

Model: dF = sigma F dW1, dsigma = nu sigma dW2, d<W1,W2> = rho dt. With W1 = rho W2 + sqrt(1-rho^2) W3,
log sigma_t = log alpha + nu W2_t - nu^2 t/2 is exactly lognormal, int sigma dW2 = (sigma_T - alpha)/nu, and
given the volatility path (sigma_T, V = int_0^T sigma^2 dt)
    F_T = F0 exp(rho (sigma_T - alpha)/nu - rho^2 V/2) * exp(-(1-rho^2) V/2 + sqrt((1-rho^2) V) Z),  Z ~ N(0,1),
so the call price is E[Black(F', K, total variance (1-rho^2) V)] with F' = F0 exp(rho (sigma_T-alpha)/nu - rho^2 V/2)
(Romano-Touzi conditional Monte Carlo). V is integrated on a fine grid by the trapezoidal rule.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from src.black import black_vega, implied_vol_otm
from src.heat_kernel import mckean_kernel
from src.hyperbolic import poincare_distance

_BATCH_ELEMENTS = 8_000_000


@dataclass
class McSmile:
    """Monte Carlo smile: OTM prices, their standard errors, implied vols and delta-method vol standard errors."""

    strikes: np.ndarray
    price: np.ndarray
    price_se: np.ndarray
    vol: np.ndarray
    vol_se: np.ndarray
    n_paths: int


def simulate_vol_paths(rng: np.random.Generator, n_paths: int, T: float, alpha: float, nu: float,
                       n_steps: int, antithetic: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Terminal volatility sigma_T and integrated variance V = int sigma^2 dt (trapezoid on n_steps).

    With antithetic=True the second half of the paths uses -W2; the returned arrays hold the first half
    followed by the mirrored half (n_paths must be even).
    """
    n_base = n_paths // 2 if antithetic else n_paths
    dt = T / n_steps
    dw = rng.standard_normal((n_base, n_steps)) * np.sqrt(dt)
    sig_T = np.empty(n_paths)
    var = np.empty(n_paths)
    t_grid = np.arange(1, n_steps + 1) * dt
    signs = (1.0, -1.0) if antithetic else (1.0,)
    for k, sgn in enumerate(signs):
        w = np.cumsum(sgn * dw, axis=1)
        s2 = alpha**2 * np.exp(2.0 * nu * w - nu**2 * t_grid)
        v = dt * (s2.sum(axis=1) - 0.5 * s2[:, -1] + 0.5 * alpha**2)
        sl = slice(k * n_base, (k + 1) * n_base)
        sig_T[sl] = np.sqrt(s2[:, -1])
        var[sl] = v
    return sig_T, var


def conditional_otm_price(sig_T: np.ndarray, var: np.ndarray, F: float, K: np.ndarray, alpha: float,
                          nu: float, rho: float) -> np.ndarray:
    """Per-path conditional OTM option value (call for K >= F, put for K < F); shape (n_paths, n_strikes).

    Forward F' = F exp(rho (sigma_T - alpha)/nu - rho^2 V/2), total variance w = (1-rho^2) V.
    """
    K = np.asarray(K, float)
    fp = F * np.exp(rho * (sig_T - alpha) / nu - 0.5 * rho**2 * var)[:, None]
    sd = np.sqrt((1.0 - rho**2) * var)[:, None]
    d1 = (np.log(fp / K) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    call = fp * ndtr(d1) - K * ndtr(d2)
    put = K * ndtr(-d2) - fp * ndtr(-d1)
    return np.where(K >= F, call, put)


def _price_to_vol(prices: np.ndarray, F: float, K: np.ndarray, T: float) -> np.ndarray:
    """Implied vols from OTM prices (calls for K >= F, puts for K < F)."""
    call = np.where(K >= F, prices, prices + (F - K))
    return np.array([implied_vol_otm(c, F, k, T) for c, k in zip(call, K)])


def mc_smile(F: float, K: np.ndarray, T: float, alpha: float, nu: float, rho: float, n_paths: int,
             n_steps: int, seed: int, batch: int | None = None) -> McSmile:
    """Conditional Monte Carlo smile with antithetic variates; running sums over batches (low memory).

    The standard error of each price uses the antithetic pair averages as the iid unit; the implied vol standard
    error is price_se / vega (delta method).
    """
    K = np.asarray(K, float)
    batch = batch or max(2, (_BATCH_ELEMENTS // n_steps) // 2 * 2)
    rng = np.random.default_rng(seed)
    s1 = np.zeros(K.size)
    s2 = np.zeros(K.size)
    n_done = 0
    while n_done < n_paths:
        nb = min(batch, n_paths - n_done)
        nb -= nb % 2
        sig_T, var = simulate_vol_paths(rng, nb, T, alpha, nu, n_steps)
        pairs = 0.5 * (conditional_otm_price(sig_T[: nb // 2], var[: nb // 2], F, K, alpha, nu, rho)
                       + conditional_otm_price(sig_T[nb // 2:], var[nb // 2:], F, K, alpha, nu, rho))
        s1 += pairs.sum(axis=0)
        s2 += (pairs**2).sum(axis=0)
        n_done += nb
    n_pairs = n_done // 2
    price = s1 / n_pairs
    se = np.sqrt(np.maximum(s2 / n_pairs - price**2, 0.0) / n_pairs)
    vol = _price_to_vol(price, F, K, T)
    vega = black_vega(F, K, T, vol)
    return McSmile(K, price, se, vol, se / vega, n_done)


def euler_joint_price(F: float, K: np.ndarray, T: float, alpha: float, nu: float, rho: float, n_paths: int,
                      n_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Brute-force log-Euler scheme for (log F, log sigma); returns OTM prices and standard errors."""
    K = np.asarray(K, float)
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    x = np.zeros(n_paths)
    ls = np.full(n_paths, np.log(alpha))
    for _ in range(n_steps):
        z2 = rng.standard_normal(n_paths)
        z1 = rho * z2 + np.sqrt(1.0 - rho**2) * rng.standard_normal(n_paths)
        sig = np.exp(ls)
        x += -0.5 * sig**2 * dt + sig * np.sqrt(dt) * z1
        ls += -0.5 * nu**2 * dt + nu * np.sqrt(dt) * z2
    f_T = F * np.exp(x)
    payoff = np.where(K >= F, np.maximum(f_T[:, None] - K, 0.0), np.maximum(K - f_T[:, None], 0.0))
    return payoff.mean(axis=0), payoff.std(axis=0, ddof=1) / np.sqrt(n_paths)


@dataclass
class ConditionedPath:
    """Conditional mean path of (xi, eta) given the terminal log-forward, on the full time grid."""

    t: np.ndarray
    xi: np.ndarray
    eta: np.ndarray
    ess: float
    n_paths: int


def geodesic_path(p0: tuple[float, float], p1: tuple[float, float], u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points of the hyperbolic geodesic between p0 and p1 (upper half plane) at constant hyperbolic speed.

    u in [0, 1] is the fraction of hyperbolic arc length. The geodesic is the semicircle centred on the xi axis;
    arc length along it is proportional to ln tan(theta/2).
    """
    (x1, y1), (x2, y2) = p0, p1
    u = np.asarray(u, float)
    if abs(x2 - x1) < 1e-14 * (1.0 + abs(x1)):
        return np.full_like(u, x1), y1 * (y2 / y1) ** u
    c = (x2**2 + y2**2 - x1**2 - y1**2) / (2.0 * (x2 - x1))
    radius = np.hypot(x1 - c, y1)
    lam1, lam2 = (np.log(np.tan(0.5 * np.arctan2(y, x - c))) for x, y in (p0, p1))
    theta = 2.0 * np.arctan(np.exp(lam1 + u * (lam2 - lam1)))
    return c + radius * np.cos(theta), radius * np.sin(theta)


def _conditioned_batch(rng: np.random.Generator, nb: int, T: float, alpha: float, nu: float, rho: float,
                       x_target: float, n_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weights, xi paths and eta paths of nb unconditioned vol paths with the xi path bridged to x_T = x_target.

    Given the eta path, xi has independent Gaussian increments N(-dV/(2 s), dV) (s = sqrt(1-rho^2), dV the
    integrated variance of the step); the weight is the density of x_T at x_target and the bridge is the exact
    Gaussian conditioning of the increments on their sum.
    """
    s = np.sqrt(1.0 - rho**2)
    dt = T / n_steps
    t_grid = np.arange(n_steps + 1) * dt
    w = np.concatenate([np.zeros((nb, 1)), np.cumsum(rng.standard_normal((nb, n_steps)) * np.sqrt(dt), axis=1)], axis=1)
    eta = (alpha / nu) * np.exp(nu * w - 0.5 * nu**2 * t_grid)
    s2 = (nu * eta) ** 2
    dv = 0.5 * dt * (s2[:, :-1] + s2[:, 1:])
    var = dv.sum(axis=1)
    xi0 = -rho * alpha / nu / s
    xi_t = (x_target - rho * nu * eta[:, -1]) / s
    d_star = xi_t - xi0
    inc = -dv / (2.0 * s) + np.sqrt(dv) * rng.standard_normal((nb, n_steps))
    inc += dv / var[:, None] * (d_star - inc.sum(axis=1))[:, None]
    xi = xi0 + np.concatenate([np.zeros((nb, 1)), np.cumsum(inc, axis=1)], axis=1)
    z = (d_star + var / (2.0 * s)) / np.sqrt(var)
    weight = np.exp(-0.5 * z**2) / np.sqrt(var)
    return weight, xi, eta


def conditioned_mean_path(T: float, alpha: float, nu: float, rho: float, x_target: float, n_paths: int,
                          n_steps: int, seed: int, batch: int = 20000) -> ConditionedPath:
    """Weighted average of (xi_t, eta_t) over paths conditioned on log(F_T/F_0) = x_target (beta = 1).

    Only running weighted sums on the time grid are stored. ess = (sum w)^2 / sum w^2 is the effective sample size.
    """
    rng = np.random.default_rng(seed)
    sw = sw2 = 0.0
    sxi = np.zeros(n_steps + 1)
    seta = np.zeros(n_steps + 1)
    done = 0
    while done < n_paths:
        nb = min(batch, n_paths - done)
        weight, xi, eta = _conditioned_batch(rng, nb, T, alpha, nu, rho, x_target, n_steps)
        sw += weight.sum()
        sw2 += (weight**2).sum()
        sxi += weight @ xi
        seta += weight @ eta
        done += nb
    return ConditionedPath(np.linspace(0.0, T, n_steps + 1), sxi / sw, seta / sw, sw**2 / sw2, done)


@dataclass
class Rho0Functional:
    """E[exp(-V/8) | endpoints] at rho = 0 with its Monte Carlo error and companion estimates."""

    functional: float
    functional_se: float
    mean_v: float
    var_v: float
    jensen_cumulant: float
    density_ratio: float
    ess: float


def _lognormal_density(y: float, mu: float, sd: float) -> float:
    return float(np.exp(-0.5 * ((np.log(y) - mu) / sd) ** 2) / (y * sd * np.sqrt(2.0 * np.pi)))


def rho0_functional(T: float, alpha: float, nu: float, x_move: float, sigma_T: float, n_paths: int, n_steps: int,
                    seed: int, batch: int = 20000) -> Rho0Functional:
    """Path functional E[exp(-V/8) | x_T = x_move, sigma_T] of the rho = 0 SABR density (beta = 1), V = int sigma^2 dt.

    At rho = 0 the SABR generator is (nu^2/2)(eta^2 Laplacian - eta^2/4 d_x), so the density factorises as
    e^{x_move/2}-weighted hyperbolic heat kernel (heat time nu^2 T) times this functional (Feynman-Kac). Given a
    Brownian-bridge volatility path, x_T is N(-V/2, V): with weights w = exp(-x^2/(2V))/sqrt(V) (the hyperbolic
    Brownian motion, for which x_T ~ N(0, V)) the functional is the weighted mean of exp(-V/8).
    density_ratio = (sum w / (n sqrt(2 pi))) * lognormal pdf(eta_T) * eta_T^2 divided by the exact McKean kernel
    of the hyperbolic Brownian motion (it must equal 1), validating heat time and normalisation.
    jensen_cumulant = exp(-E[V]/8 + Var[V]/128): the second-order cumulant (Jensen gap) approximation.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    t_grid = np.arange(n_steps + 1) * dt
    w_T = (np.log(sigma_T / alpha) + 0.5 * nu**2 * T) / nu
    sw = sw2 = swf = swf2 = sw2f = swv = swv2 = 0.0
    done = 0
    while done < n_paths:
        nb = min(batch, n_paths - done)
        b = np.concatenate([np.zeros((nb, 1)), np.cumsum(rng.standard_normal((nb, n_steps)) * np.sqrt(dt), axis=1)], axis=1)
        w = b - (t_grid / T) * b[:, -1:] + (t_grid / T) * w_T
        s2 = alpha**2 * np.exp(2.0 * nu * w - nu**2 * t_grid)
        var = dt * (s2.sum(axis=1) - 0.5 * (s2[:, 0] + s2[:, -1]))
        weight = np.exp(-0.5 * x_move**2 / var) / np.sqrt(var)
        f = np.exp(-var / 8.0)
        sw += weight.sum()
        sw2 += (weight**2).sum()
        swf += (weight * f).sum()
        swf2 += (weight**2 * f**2).sum()
        sw2f += (weight**2 * f).sum()
        swv += (weight * var).sum()
        swv2 += (weight * var**2).sum()
        done += nb
    fn = swf / sw
    se = np.sqrt(max(swf2 - 2.0 * fn * sw2f + fn**2 * sw2, 0.0)) / sw
    mean_v = swv / sw
    var_v = swv2 / sw - mean_v**2
    d = float(poincare_distance(0.0, alpha / nu, x_move, sigma_T / nu, 1.0))
    tau = nu**2 * T
    eta_pdf = _lognormal_density(sigma_T / nu, np.log(alpha / nu) - 0.5 * tau, np.sqrt(tau))
    ratio = sw / done / np.sqrt(2.0 * np.pi) * eta_pdf * (sigma_T / nu) ** 2 / mckean_kernel(d, tau)
    return Rho0Functional(fn, se, mean_v, var_v, float(np.exp(-mean_v / 8.0 + var_v / 128.0)), ratio, sw**2 / sw2)
