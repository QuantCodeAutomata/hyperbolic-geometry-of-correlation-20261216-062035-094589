"""Heat kernel of the hyperbolic plane H^2 (curvature -1): exact McKean kernel and the Varadhan form (paper Sec. 8).

Convention: heat time tau is the time of the generator Delta/2 (Brownian motion in H^2), so the Gaussian
factor is exp(-d^2/(2 tau)). A SABR path of maturity T has tau = nu^2 T in the unit-curvature chart.
With this convention
    p_tau(d) = sqrt(2) e^{-tau/8} (2 pi tau)^(-3/2) int_d^inf s e^{-s^2/(2 tau)} / sqrt(cosh s - cosh d) ds,
    p_Var(d) = (2 pi tau)^(-1) e^{-d^2/(2 tau)} sqrt(d / sinh d)  (van Vleck-Morette factor in dimension 2),
and p_tau / p_Var = 1 + O(tau) uniformly in d.
"""

import numpy as np
from scipy.integrate import quad

_EXPONENT_CUTOFF = 60.0


def _volume_factor(d: float) -> float:
    """Van Vleck-Morette factor sqrt(d / sinh d) of H^2 (1 at d = 0)."""
    return 1.0 if d < 1e-8 else float(np.sqrt(d / np.sinh(d)))


def _scaled_integral(d: float, tau: float) -> float:
    """J = e^{d^2/(2 tau)} int_d^inf s e^{-s^2/(2 tau)} / sqrt(cosh s - cosh d) ds, with s = d + w^2.

    cosh s - cosh d = 2 sinh(d + u) sinh(u), u = w^2/2, so the substitution removes the endpoint
    singularity; the Gaussian factor is divided out so that small tau and large d do not underflow.
    """
    w_max = np.sqrt(-d + np.sqrt(d * d + 2.0 * _EXPONENT_CUTOFF * tau))

    def integrand(w: float) -> float:
        u = 0.5 * w * w
        sinhc = np.sinh(u) / u if u > 1e-8 else 1.0
        return 2.0 * (d + w * w) / np.sqrt(np.sinh(d + u) * sinhc) * np.exp(-(2.0 * d * w * w + w**4) / (2.0 * tau))

    scale = np.sqrt(tau / max(d, np.sqrt(tau)))
    pts = [scale * k for k in (1.0, 3.0, 10.0) if scale * k < w_max]
    val, _ = quad(integrand, 0.0, w_max, points=pts or None, epsabs=0.0, epsrel=1e-13, limit=400)
    return val


def mckean_log_ratio(d: float, tau: float) -> float:
    """log of p_tau(d) / p_Var(d), computed without forming the underflowing Gaussian factor."""
    j = _scaled_integral(d, tau)
    return float(np.log(np.sqrt(2.0) * j / (2.0 * np.pi * tau) ** 0.5 / _volume_factor(d)) - tau / 8.0)


def mckean_kernel(d: float, tau: float) -> float:
    """Exact heat kernel p_tau(d) of Delta/2 on H^2 with respect to the hyperbolic area measure (McKean)."""
    j = _scaled_integral(d, tau)
    return float(np.sqrt(2.0) * np.exp(-tau / 8.0 - d * d / (2.0 * tau)) * j / (2.0 * np.pi * tau) ** 1.5)


def varadhan_kernel(d: float, tau: float, volume_factor: bool = True) -> float:
    """Varadhan form (2 pi tau)^(-1) e^{-d^2/(2 tau)} [sqrt(d/sinh d)]; volume_factor=False drops the bracket."""
    vv = _volume_factor(d) if volume_factor else 1.0
    return float(np.exp(-d * d / (2.0 * tau)) * vv / (2.0 * np.pi * tau))


def relative_error(d: float, tau: float, volume_factor: bool = True) -> float:
    """|p_Var / p_tau - 1| of the Varadhan form against the exact kernel."""
    vv = 1.0 if volume_factor else _volume_factor(d)
    return float(abs(np.exp(-mckean_log_ratio(d, tau)) / vv - 1.0))


def total_mass(tau: float, d_max: float = 40.0) -> float:
    """Integral of the exact kernel over H^2: int_0^inf 2 pi sinh(d) p_tau(d) dd (must equal 1)."""
    val, _ = quad(lambda d: 2.0 * np.pi * np.sinh(d) * mckean_kernel(d, tau), 0.0, d_max, epsabs=1e-13, epsrel=1e-12, limit=400)
    return float(val)


def heat_equation_residual(d: float, tau: float, h: float = 1e-3) -> float:
    """|d_tau p - (1/2)(p'' + coth(d) p')| / |d_tau p| by 4th-order central differences (d > 0)."""
    def stencil(f, x: float, step: float) -> tuple[float, float]:
        f1 = (-f(x + 2 * step) + 8 * f(x + step) - 8 * f(x - step) + f(x - 2 * step)) / (12 * step)
        f2 = (-f(x + 2 * step) + 16 * f(x + step) - 30 * f(x) + 16 * f(x - step) - f(x - 2 * step)) / (12 * step**2)
        return f1, f2

    dp_dtau, _ = stencil(lambda t: mckean_kernel(d, t), tau, h * tau)
    dp_dd, d2p = stencil(lambda x: mckean_kernel(x, tau), d, h * d)
    return float(abs(dp_dtau - 0.5 * (d2p + dp_dd / np.tanh(d))) / abs(dp_dtau))
