"""SABR implied volatility (Hagan et al. 2002, eq. (A.69)), complex-step Jacobians and smile metrics.

Parameter convention everywhere: theta = (alpha, beta, nu, rho).
"""

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import ndtr

from src.black import black_vega

_SERIES_SWITCH = 1e-2  # |Re z| below which z/x(z) is evaluated by its Taylor series (error ~ z^7)


def _z_over_x_series(z: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Taylor expansion of z/x(z) around z = 0 up to z^6 (coefficients derived symbolically)."""
    r2 = rho * rho
    c = [
        1.0,
        -rho / 2,
        -(3 * r2 - 2) / 12,
        -rho * (6 * r2 - 5) / 24,
        -(225 * r2**2 - 240 * r2 + 34) / 720,
        -rho * (210 * r2**2 - 275 * r2 + 74) / 480,
        -(39690 * r2**3 - 61740 * r2**2 + 24381 * r2 - 1468) / 60480,
    ]
    out = c[-1] + 0 * z
    for coef in c[-2::-1]:
        out = out * z + coef
    return out


def _x_function(z: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """x(z) = log((sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho)), cancellation-free for rho -> 1."""
    s = np.sqrt(1.0 - 2.0 * rho * z + z * z)
    direct = np.log((s + z - rho) / (1.0 - rho))
    # (s + z - rho)(s - z + rho) = 1 - rho^2: stable form when z < rho
    alt = np.log((1.0 + rho) / (s - z + rho))
    return np.where(np.real(z - rho) >= 0, direct, alt)


def z_over_x(z: np.ndarray, rho: np.ndarray | complex) -> np.ndarray:
    """z / x(z) with a smooth series branch near z = 0; complex-safe (selection uses Re z only)."""
    z = np.asarray(z)
    rho = np.asarray(rho)
    small = np.abs(np.real(z)) < _SERIES_SWITCH
    z_safe = np.where(small, 1.0 + 0 * z, z)
    with np.errstate(all="ignore"):
        full = z_safe / _x_function(z_safe, rho)
    return np.where(small, _z_over_x_series(z, rho), full)


def hagan_implied_vol(
    K: np.ndarray | float,
    F: float,
    T: float,
    alpha: complex,
    beta: complex,
    nu: complex,
    rho: complex,
    include_time_correction: bool = True,
) -> np.ndarray:
    """Black implied vol of the SABR model, Hagan et al. (2002) eq. (A.69); vectorised over K.

    Custom implementation. Works with complex alpha, beta, nu, rho (complex-step differentiation).
    Requires |rho| < 1. With include_time_correction=False the O(T) bracket is dropped.
    """
    K = np.asarray(K, dtype=float)
    log_fk = np.log(F / K)
    one_b = 1.0 - beta
    fk = F * K
    fk_pow = np.exp(0.5 * one_b * np.log(fk))  # (FK)^((1-beta)/2)
    z = nu / alpha * fk_pow * log_fk
    denom = fk_pow * (1.0 + one_b**2 / 24.0 * log_fk**2 + one_b**4 / 1920.0 * log_fk**4)
    vol = alpha / denom * z_over_x(z, rho)
    if include_time_correction:
        corr = (
            one_b**2 / 24.0 * alpha**2 / fk_pow**2
            + 0.25 * rho * beta * nu * alpha / fk_pow
            + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
        )
        vol = vol * (1.0 + corr * T)
    return vol


def complex_step_jacobian(fun, theta: np.ndarray, h: float = 1e-30) -> np.ndarray:
    """Jacobian d fun_k / d theta_i by complex-step differentiation (fun: complex theta -> vector)."""
    theta = np.asarray(theta, dtype=float)
    cols = []
    for i in range(theta.size):
        t = theta.astype(complex)
        t[i] += 1j * h
        cols.append(np.imag(np.asarray(fun(t))) / h)
    return np.stack(cols, axis=1)


def richardson_jacobian(fun, theta: np.ndarray, rel_step: float = 0.2, levels: int = 4) -> np.ndarray:
    """Central-difference Jacobian with Richardson extrapolation (h, h/2, h/4, ...), O(h^(2*levels))."""
    theta = np.asarray(theta, dtype=float)
    cols = []
    for i in range(theta.size):
        h0 = rel_step * max(abs(theta[i]), 0.1)
        tab = []
        for j in range(levels):
            h = h0 / 2**j
            tp, tm = theta.copy(), theta.copy()
            tp[i] += h
            tm[i] -= h
            tab.append((np.real(fun(tp)) - np.real(fun(tm))) / (2 * h))
        for m in range(1, levels):
            f = 4.0**m
            tab = [(f * tab[j + 1] - tab[j]) / (f - 1) for j in range(len(tab) - 1)]
        cols.append(tab[0])
    return np.stack(cols, axis=1)


def smile_fun(F: float, K: np.ndarray, T: float, include_time_correction: bool = True):
    """Return theta -> Hagan implied vols at strikes K (used with the Jacobian helpers)."""
    return lambda th: hagan_implied_vol(K, F, T, th[0], th[1], th[2], th[3], include_time_correction)


def vega_weights(F: float, K: np.ndarray, T: float, vols: np.ndarray) -> np.ndarray:
    """Black vega of each strike, normalised to sum 1."""
    v = black_vega(F, K, T, vols)
    return v / v.sum()


def flat_weights(K: np.ndarray) -> np.ndarray:
    """Equal weights 1/N."""
    n = np.asarray(K).size
    return np.full(n, 1.0 / n)


def smile_metric_G(
    theta: np.ndarray, F: float, K: np.ndarray, T: float, weights: np.ndarray, include_time_correction: bool = True
) -> np.ndarray:
    """Smile metric G_ij = sum_k w_k dsigma_k/dtheta_i dsigma_k/dtheta_j (paper eq. 20)."""
    J = complex_step_jacobian(smile_fun(F, K, T, include_time_correction), theta)
    return J.T @ (weights[:, None] * J)


def soft_direction(G: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Eigen-decomposition of G: (eigenvalues ascending, unit eigenvectors as columns, cond number).

    Each eigenvector is signed so that its largest-magnitude component is positive.
    """
    w, V = np.linalg.eigh(G)
    idx = np.argmax(np.abs(V), axis=0)
    V = V * np.sign(V[idx, np.arange(V.shape[1])])
    return w, V, float(w[-1] / w[0])


def strike_grid(lo: float, hi: float, n: int) -> np.ndarray:
    """n log-spaced strike ratios K/F in [lo, hi]."""
    return np.exp(np.linspace(np.log(lo), np.log(hi), n))


def _d2_central8(y: np.ndarray, dx: float) -> np.ndarray:
    """Second derivative of uniformly sampled y, 8th-order central stencil; output shorter by 4 per side."""
    c = np.array([-1 / 560, 8 / 315, -1 / 5, 8 / 5, -205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560])
    n = y.shape[0]
    out = sum(c[j] * y[j : n - 8 + j] for j in range(9))
    return out / dx**2


def _uniform_step(K_grid: np.ndarray) -> float:
    dK = float(K_grid[1] - K_grid[0])
    assert np.allclose(np.diff(K_grid), dK, rtol=1e-9, atol=0), "strike grid must be uniform"
    assert K_grid[0] - 4 * dK > 0, "grid too close to K = 0 for the 8th-order stencil"
    return dK


def _extended(K_grid: np.ndarray, dK: float) -> np.ndarray:
    return K_grid[0] + dK * np.arange(-4, K_grid.size + 4)


def _ncdf_c(x: np.ndarray) -> np.ndarray:
    """Standard normal cdf for real or complex-step arguments: ndtr(Re x) + i Im(x) phi(Re x)."""
    xr = np.real(x)
    return ndtr(xr) + 1j * np.imag(x) * np.exp(-0.5 * xr**2) / np.sqrt(2 * np.pi)


def _black_call(F: float, K: np.ndarray, T: float, vol: np.ndarray) -> np.ndarray:
    """Black call price for real or complex-step vol (first-order complex perturbations only)."""
    sd = vol * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    price = F * _ncdf_c(d1) - K * _ncdf_c(d1 - sd)
    return price if np.iscomplexobj(vol) else np.real(price)


def bl_density(
    theta: np.ndarray, F: float, K_grid: np.ndarray, T: float, include_time_correction: bool = True
) -> np.ndarray:
    """Breeden-Litzenberger density f = d^2 C/dK^2 of the Black price at the Hagan vol.

    K_grid must be uniform; the second derivative uses an 8th-order central stencil
    (the grid is extended by four points on each side internally).
    """
    K_grid = np.asarray(K_grid, float)
    dK = _uniform_step(K_grid)
    Ke = _extended(K_grid, dK)
    vol = hagan_implied_vol(Ke, F, T, *theta, include_time_correction=include_time_correction)
    price = _black_call(F, Ke, T, vol)
    return _d2_central8(price, dK)


def bl_density_gradient(
    theta: np.ndarray, F: float, K_grid: np.ndarray, T: float, include_time_correction: bool = True
) -> np.ndarray:
    """d f(K)/d theta_i, shape (len(K_grid), 4): complex-step derivative of the call price, then d^2/dK^2."""
    K_grid = np.asarray(K_grid, float)
    dK = _uniform_step(K_grid)
    Ke = _extended(K_grid, dK)

    def price(th: np.ndarray) -> np.ndarray:
        vol = hagan_implied_vol(Ke, F, T, th[0], th[1], th[2], th[3], include_time_correction)
        return _black_call(F, Ke, T, vol)

    dC = complex_step_jacobian(price, theta)
    return np.stack([_d2_central8(dC[:, i], dK) for i in range(4)], axis=1)


def fisher_metric(
    theta: np.ndarray, F: float, T: float, K_grid: np.ndarray, f_min: float = 1e-8, include_time_correction: bool = True
) -> np.ndarray:
    """Fisher-Rao metric of the BL density: int f^{-1} (d_i f)(d_j f) dK over {f > f_min}.

    K_grid is a uniform strike grid; trapezoidal quadrature on the grid points where f > f_min.
    """
    K_grid = np.asarray(K_grid, float)
    f = bl_density(theta, F, K_grid, T, include_time_correction)
    df = bl_density_gradient(theta, F, K_grid, T, include_time_correction)
    mask = f > f_min
    integrand = np.zeros((K_grid.size, 4, 4))
    integrand[mask] = df[mask, :, None] * df[mask, None, :] / f[mask, None, None]
    return trapezoid(integrand, K_grid, axis=0)
