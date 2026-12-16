"""Tests of the SPD matrix toolkit (paper Sec. 3: affine-invariant geometry, Eqs. 17-19)."""

import numpy as np
import pytest

from src import spd


@pytest.fixture(scope="module")
def pairs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return spd.random_spd(rng, 50, 4, 0.1, 10.0), spd.random_spd(rng, 50, 4, 0.1, 10.0)


def test_matrix_functions_roundtrip(pairs) -> None:
    S = pairs[0]
    assert np.allclose(spd.sym_expm(spd.sym_logm(S)), S, rtol=1e-10)
    root = spd.sym_sqrtm(S)
    assert np.allclose(root @ root, S, rtol=1e-10)
    assert np.allclose(spd.sym_inv_sqrtm(S) @ root, np.eye(4), atol=1e-10)


def test_distance_axioms_and_invariance(pairs) -> None:
    A, B = pairs
    d = spd.affine_invariant_distance(A, B)
    assert np.allclose(d, spd.affine_invariant_distance(B, A))
    assert np.allclose(spd.affine_invariant_distance(A, A), 0.0, atol=1e-6)
    G = np.random.default_rng(1).normal(size=(4, 4)) + 3 * np.eye(4)
    assert np.allclose(spd.affine_invariant_distance(G @ A @ G.T, G @ B @ G.T), d, rtol=1e-9)


def test_scale_shape_roundtrip_and_eq19() -> None:
    rng = np.random.default_rng(2)
    A, B = spd.random_spd(rng, 500, 2, 0.1, 10.0), spd.random_spd(rng, 500, 2, 0.1, 10.0)
    assert np.allclose(spd.scale_shape_to_spd2(*spd.spd2_to_scale_shape(A)), A, rtol=1e-10)
    d_ai, d_dec = spd.affine_invariant_distance(A, B), spd.spd2_distance_decomposed(A, B)
    assert np.abs(d_ai - d_dec).max() < 1e-11


def test_correlation_is_tanh_of_distance_to_zero_correlation_axis() -> None:
    k = np.array([1.0, 3.0, 20.0])
    rho = 0.9
    xi, eta = k * rho, k * np.sqrt(1 - rho**2)
    dist = np.arcsinh(xi / eta)
    assert np.allclose(np.tanh(dist), rho)
    d_axis = spd.hyperbolic_distance_h2(xi, eta, 0.0, k)  # foot of the perpendicular is (0, k)
    assert np.allclose(d_axis, np.arctanh(rho))


def test_hyperbolic_distance_known_value() -> None:
    assert np.isclose(spd.hyperbolic_distance_h2(0.0, 1.0, 0.0, np.e), 1.0)


def test_means_of_identical_matrices_and_commuting_case() -> None:
    rng = np.random.default_rng(3)
    S = spd.random_spd(rng, 1, 3, 0.5, 2.0)[0]
    stack = np.repeat(S[None], 5, axis=0)
    for mean in (spd.euclidean_mean, spd.log_euclidean_mean, spd.karcher_mean, spd.bures_wasserstein_mean):
        assert np.allclose(mean(stack), S, rtol=1e-8)
    diag = np.stack([np.diag([1.0, 4.0]), np.diag([4.0, 1.0])])
    assert np.allclose(spd.karcher_mean(diag), 2.0 * np.eye(2))
    assert np.allclose(spd.bures_wasserstein_mean(diag), 2.25 * np.eye(2))
    assert np.allclose(spd.euclidean_mean(diag), 2.5 * np.eye(2))


def test_karcher_is_stationary_and_log_euclid_has_geometric_determinant(pairs) -> None:
    Ss = pairs[0][:10]
    K = spd.karcher_mean(Ss)
    inv_root = spd.sym_inv_sqrtm(K)
    grad = np.mean(spd.sym_logm(inv_root @ Ss @ inv_root), axis=0)
    assert np.linalg.norm(grad) < 1e-9
    log_dets = np.linalg.slogdet(Ss)[1]
    for mean in (spd.karcher_mean, spd.log_euclidean_mean):
        assert np.isclose(np.linalg.slogdet(mean(Ss))[1], log_dets.mean())
    assert np.linalg.slogdet(spd.euclidean_mean(Ss))[1] > log_dets.mean()  # AM >= GM of determinants


def test_two_point_karcher_mean_is_geodesic_midpoint(pairs) -> None:
    A, B = pairs[0][0], pairs[1][0]
    assert np.allclose(spd.karcher_mean(np.stack([A, B])), spd.geodesic(A, B, 0.5), rtol=1e-8)
    d = spd.affine_invariant_distance(A, spd.geodesic(A, B, 0.3))
    assert np.isclose(d, 0.3 * spd.affine_invariant_distance(A, B))


def test_bures_wasserstein_fixed_point(pairs) -> None:
    Ss = pairs[0][:6]
    S = spd.bures_wasserstein_mean(Ss)
    root = spd.sym_sqrtm(S)
    assert np.allclose(np.mean(spd.sym_sqrtm(root @ Ss @ root), axis=0), S, rtol=1e-8)


def test_geodesic_endpoints_and_linear_path(pairs) -> None:
    A, B = pairs[0][1], pairs[1][1]
    assert np.allclose(spd.geodesic(A, B, 0.0), A) and np.allclose(spd.geodesic(A, B, 1.0), B)
    assert np.allclose(spd.linear_path(A, B, np.array([0.0, 1.0])), np.stack([A, B]))


def test_min_variance_weights_and_risk() -> None:
    S = np.array([[0.04, 0.01], [0.01, 0.09]])
    w = spd.min_variance_weights(S)
    assert np.isclose(w.sum(), 1.0)
    assert np.isclose(w[0], (0.09 - 0.01) / (0.04 + 0.09 - 0.02))
    assert np.isclose(spd.portfolio_risk(w, S), np.sqrt(w @ S @ w))
    assert spd.portfolio_risk(w, S) <= min(np.sqrt(np.diag(S)))


def test_wishart_log_shift_matches_simulation() -> None:
    rng = np.random.default_rng(4)
    dof, p = 20, 10
    X = rng.standard_normal((20000, p, dof))
    sim = np.linalg.slogdet(X @ X.transpose(0, 2, 1) / dof)[1].mean() / p
    assert np.isclose(spd.wishart_log_shift(dof, p), -0.3411, atol=1e-4)
    assert abs(sim - spd.wishart_log_shift(dof, p)) < 5e-3
