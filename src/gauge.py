"""Gauge group of SABR parameters (paper Sec. 5, Prop. 5): affine/Mobius action on the whitened chart.

The group x_F -> A x_F + C, x_K -> A x_K + C, alpha -> A alpha (nu, rho, beta fixed) acts on the
whitened chart as the real Mobius map (xi, eta) -> (A xi + C/sqrt(1-rho^2), A eta), an element of PSL(2,R)
and hence an isometry, so every distance d(K) = |x_H(z)|/nu is unchanged (z is invariant).
"""

import numpy as np

from src.hyperbolic import cev_coordinate, cev_inverse, sabr_distance, sabr_distance_x

Array = np.ndarray | float

BP = 1e4


def apply_gauge(x_F: Array, alpha: Array, x_K: Array, A: float, C: float,
                rho: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauge action (x_F, alpha, x_K) -> (A x_F + C, A alpha, A x_K + C); rho is accepted for symmetry only."""
    assert A > 0.0
    return A * np.asarray(x_F, float) + C, A * np.asarray(alpha, float), A * np.asarray(x_K, float) + C


def mobius_whitened(xi: Array, eta: Array, A: float, C: float, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """Action of the gauge element on the whitened chart: M(A, C/sqrt(1-rho^2))."""
    return A * np.asarray(xi, float) + C / np.sqrt(1.0 - rho**2), A * np.asarray(eta, float)


def mobius_apply(w: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """PSL(2,R) action w -> (a w + b)/(c w + d) on the upper half plane (ad - bc = 1)."""
    assert abs(a * d - b * c - 1.0) < 1e-12
    return (a * w + b) / (c * w + d)


def gauge_state(F: float, alpha: float, beta: float, A: float, C: float) -> tuple[float, float]:
    """Transformed forward and vol-of-forward: F' = F_of(A x_F + C), alpha' = A alpha."""
    return float(cev_inverse(A * cev_coordinate(F, beta) + C, beta)), A * alpha


def gauge_strikes(K: Array, beta: float, A: float, C: float) -> np.ndarray:
    """Transformed strikes K' = F_of(A x_K + C)."""
    return cev_inverse(A * cev_coordinate(K, beta) + C, beta)


def gauge_distance_difference(F: float, alpha: float, K: Array, beta: float, nu: float, rho: float,
                              A: float, C: float) -> np.ndarray:
    """d(K; F, alpha) - d(K'; F', alpha') computed through the transformed (F', K', alpha') parameters."""
    Fp, ap = gauge_state(F, alpha, beta, A, C)
    return sabr_distance(F, alpha, K, beta, nu, rho) - sabr_distance(Fp, ap, gauge_strikes(K, beta, A, C), beta, nu, rho)


def gauge_smile_discrepancy_bp(F: float, alpha: float, K: Array, beta: float, nu: float, rho: float,
                               A: float, C: float) -> np.ndarray:
    """Smile discrepancy in bp: |sigma_BS(K) - sigma'_BS(K')| with sigma = |log(F/K)|/d(K) and
    sigma' = |log(F'/K')|/d(K) (same distance, transformed log-moneyness)."""
    K = np.asarray(K, float)
    d = sabr_distance(F, alpha, K, beta, nu, rho)
    Fp, _ = gauge_state(F, alpha, beta, A, C)
    Kp = gauge_strikes(K, beta, A, C)
    return BP * np.abs(np.abs(np.log(F / K)) / d - np.abs(np.log(Fp / Kp)) / d)


def gauge_residual_vs_rho(F: float, alpha: float, K: Array, beta: float, nu: float, rho_ref: float, rho_alt: float,
                          log_A: float, C: float) -> float:
    """Converse test: max_K |d_ref(K) - d_alt'(K)| where the alternative-rho model has its state gauged
    by (A, C) (x_F -> A x_F + C, alpha -> A alpha) and the strikes stay fixed."""
    x_F, x_K = cev_coordinate(F, beta), cev_coordinate(K, beta)
    A = np.exp(log_A)
    d_ref = sabr_distance_x(x_F, alpha, x_K, nu, rho_ref)
    d_alt = sabr_distance_x(A * x_F + C, A * alpha, x_K, nu, rho_alt)
    return float(np.max(np.abs(d_ref - d_alt)))


def gauge_smile_discrepancy_direct_bp(F: float, alpha: float, K: Array, beta: float, nu: float, rho: float,
                                      A: float, C: float) -> np.ndarray:
    """Smile discrepancy in bp with both smiles fully recomputed: the transformed one from (F', alpha', K')."""
    K = np.asarray(K, float)
    Fp, ap = gauge_state(F, alpha, beta, A, C)
    Kp = gauge_strikes(K, beta, A, C)
    d = sabr_distance(F, alpha, K, beta, nu, rho)
    d_prime = sabr_distance(Fp, ap, Kp, beta, nu, rho)
    return BP * np.abs(np.abs(np.log(F / K)) / d - np.abs(np.log(Fp / Kp)) / d_prime)
