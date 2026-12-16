"""Symmetric positive-definite (SPD) matrix toolkit: matrix functions, metrics, means, paths.

All functions accept a single matrix (p, p) or a stack (..., p, p); the matrix functions are
computed through the symmetric eigendecomposition (numpy.linalg.eigh), which is exact for SPD input.
"""

import numpy as np
from scipy.special import digamma

ArrayLike = np.ndarray


def _sym(S: ArrayLike) -> ArrayLike:
    """Symmetrise a matrix (stack) to remove round-off asymmetry."""
    return 0.5 * (S + np.swapaxes(S, -1, -2))


def _eig_apply(S: ArrayLike, f) -> ArrayLike:
    """Apply a scalar function f to the spectrum of a symmetric matrix (stack)."""
    w, V = np.linalg.eigh(_sym(S))
    return np.einsum("...ik,...k,...jk->...ij", V, f(w), V)


def sym_logm(S: ArrayLike) -> ArrayLike:
    """Matrix logarithm of an SPD matrix."""
    return _eig_apply(S, np.log)


def sym_expm(L: ArrayLike) -> ArrayLike:
    """Matrix exponential of a symmetric matrix."""
    return _eig_apply(L, np.exp)


def sym_sqrtm(S: ArrayLike) -> ArrayLike:
    """Symmetric square root S^{1/2} of an SPD matrix."""
    return _eig_apply(S, np.sqrt)


def sym_inv_sqrtm(S: ArrayLike) -> ArrayLike:
    """Inverse symmetric square root S^{-1/2} of an SPD matrix."""
    return _eig_apply(S, lambda w: 1.0 / np.sqrt(w))


def affine_invariant_distance(S1: ArrayLike, S2: ArrayLike) -> ArrayLike:
    """d_AI(S1, S2) = ||log(S1^{-1/2} S2 S1^{-1/2})||_F (paper Sec. 3, affine-invariant metric)."""
    R = sym_inv_sqrtm(S1)
    M = _sym(R @ S2 @ R)
    w = np.linalg.eigvalsh(M)
    return np.sqrt(np.sum(np.log(w) ** 2, axis=-1))


def spd2_to_scale_shape(S: ArrayLike) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
    """Map SPD(2) -> (r, xi, eta) of paper Eq. 17.

    r = log(det S)/sqrt(2), xi = rho*sigma1/sigma2, eta = sqrt(1-rho^2)*sigma1/sigma2.
    """
    S = np.asarray(S, dtype=float)
    s11, s22, s12 = S[..., 0, 0], S[..., 1, 1], S[..., 0, 1]
    det = s11 * s22 - s12**2
    r = np.log(det) / np.sqrt(2.0)
    ratio = np.sqrt(s11 / s22)
    rho = s12 / np.sqrt(s11 * s22)
    return r, rho * ratio, np.sqrt(det / (s11 * s22)) * ratio


def scale_shape_to_spd2(r: ArrayLike, xi: ArrayLike, eta: ArrayLike) -> ArrayLike:
    """Inverse of Eq. 17: det S = exp(sqrt(2) r) = sigma1^2 sigma2^2 (1-rho^2), sigma1/sigma2 = |xi + i eta|."""
    r, xi, eta = np.broadcast_arrays(np.asarray(r, float), np.asarray(xi, float), np.asarray(eta, float))
    k2 = xi**2 + eta**2  # (sigma1/sigma2)^2
    rho = xi / np.sqrt(k2)
    det = np.exp(np.sqrt(2.0) * r)
    sigma2_sq = np.sqrt(det / (k2 * (1.0 - rho**2)))
    sigma1_sq = k2 * sigma2_sq
    s12 = rho * np.sqrt(sigma1_sq * sigma2_sq)
    out = np.empty(r.shape + (2, 2))
    out[..., 0, 0], out[..., 1, 1], out[..., 0, 1], out[..., 1, 0] = sigma1_sq, sigma2_sq, s12, s12
    return out


def hyperbolic_distance_h2(xi1: ArrayLike, eta1: ArrayLike, xi2: ArrayLike, eta2: ArrayLike) -> ArrayLike:
    """Geodesic distance on the Poincare half-plane (curvature -1, metric (dxi^2+deta^2)/eta^2)."""
    num = np.hypot(np.subtract(xi1, xi2), np.subtract(eta1, eta2))
    return 2.0 * np.arcsinh(num / (2.0 * np.sqrt(np.multiply(eta1, eta2))))


def spd2_distance_decomposed(S1: ArrayLike, S2: ArrayLike) -> ArrayLike:
    """Paper Eq. 19: d_AI = sqrt((r1-r2)^2 + 2 d_H2^2) with (r, xi, eta) from Eq. 17."""
    r1, x1, e1 = spd2_to_scale_shape(S1)
    r2, x2, e2 = spd2_to_scale_shape(S2)
    return np.sqrt((r1 - r2) ** 2 + 2.0 * hyperbolic_distance_h2(x1, e1, x2, e2) ** 2)


def euclidean_mean(Ss: ArrayLike) -> ArrayLike:
    """Arithmetic mean over the first axis of a stack of matrices."""
    return np.mean(Ss, axis=0)


def log_euclidean_mean(Ss: ArrayLike) -> ArrayLike:
    """Log-Euclidean mean expm(mean logm(S_i))."""
    return sym_expm(np.mean(sym_logm(Ss), axis=0))


def karcher_mean(Ss: ArrayLike, tol: float = 1e-12, max_iter: int = 200) -> ArrayLike:
    """Affine-invariant barycentre via S <- S^{1/2} expm(mean logm(S^{-1/2} S_i S^{-1/2})) S^{1/2}."""
    S = log_euclidean_mean(Ss)
    for _ in range(max_iter):
        root, inv_root = sym_sqrtm(S), sym_inv_sqrtm(S)
        T = np.mean(sym_logm(inv_root @ Ss @ inv_root), axis=0)
        S = _sym(root @ sym_expm(T) @ root)
        if np.linalg.norm(T) < tol:
            return S
    raise RuntimeError("karcher_mean did not converge")


def bures_wasserstein_mean(Ss: ArrayLike, tol: float = 1e-12, max_iter: int = 500) -> ArrayLike:
    """Bures-Wasserstein barycentre by the fixed-point iteration of Alvarez-Esteban et al. (2016):
    S <- S^{-1/2} (mean (S^{1/2} S_i S^{1/2})^{1/2})^2 S^{-1/2}."""
    S = euclidean_mean(Ss)
    for _ in range(max_iter):
        root, inv_root = sym_sqrtm(S), sym_inv_sqrtm(S)
        M = np.mean(sym_sqrtm(root @ Ss @ root), axis=0)
        S_new = _sym(inv_root @ M @ M @ inv_root)
        done = np.linalg.norm(S_new - S) < tol * np.linalg.norm(S)
        S = S_new
        if done:
            return S
    raise RuntimeError("bures_wasserstein_mean did not converge")


def geodesic(S0: ArrayLike, S1: ArrayLike, t: ArrayLike) -> ArrayLike:
    """Affine-invariant geodesic S0^{1/2} expm(t logm(S0^{-1/2} S1 S0^{-1/2})) S0^{1/2}.

    t may be a scalar or a 1-D array; the result then has shape (len(t), p, p)."""
    root, inv_root = sym_sqrtm(S0), sym_inv_sqrtm(S0)
    L = sym_logm(inv_root @ S1 @ inv_root)
    t = np.asarray(t, float)
    return _sym(root @ sym_expm(t[..., None, None] * L) @ root)


def linear_path(S0: ArrayLike, S1: ArrayLike, t: ArrayLike) -> ArrayLike:
    """Euclidean interpolation (1-t) S0 + t S1."""
    t = np.asarray(t, float)[..., None, None]
    return (1.0 - t) * S0 + t * S1


def min_variance_weights(S: ArrayLike) -> ArrayLike:
    """Unconstrained global minimum-variance weights S^{-1}1/(1'S^{-1}1) (shorts allowed)."""
    x = np.linalg.solve(S, np.ones(S.shape[:-1])[..., None])[..., 0]
    return x / x.sum(axis=-1, keepdims=True)


def portfolio_risk(w: ArrayLike, S: ArrayLike) -> ArrayLike:
    """Portfolio standard deviation sqrt(w'Sw)."""
    return np.sqrt(np.einsum("...i,...ij,...j->...", w, S, w))


def wishart_log_shift(dof: int, p: int) -> float:
    """b = (1/p) [sum_{i=1}^p psi((dof-i+1)/2) + p log(2/dof)]: E[logm(W/dof)] = b I for
    W ~ Wishart_p(I, dof), so the Karcher mean of Wishart covariances is biased by exp(b)."""
    i = np.arange(1, p + 1)
    return float((np.sum(digamma((dof - i + 1) / 2.0)) + p * np.log(2.0 / dof)) / p)


def random_spd(rng: np.random.Generator, size: int, p: int, eig_low: float, eig_high: float) -> ArrayLike:
    """(size, p, p) random SPD matrices: log-uniform eigenvalues in [eig_low, eig_high] and Haar-random rotations."""
    Q, R = np.linalg.qr(rng.standard_normal((size, p, p)))
    Q = Q * np.sign(np.diagonal(R, axis1=-2, axis2=-1))[:, None, :]
    eig = np.exp(rng.uniform(np.log(eig_low), np.log(eig_high), size=(size, p)))
    return _sym(np.einsum("nij,nj,nkj->nik", Q, eig, Q))
