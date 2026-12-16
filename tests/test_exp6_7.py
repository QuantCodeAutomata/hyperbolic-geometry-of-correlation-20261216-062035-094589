"""Tests for src/sabr_calibration.py and the experiment 6 / 7 scripts."""

import numpy as np
import pytest

from exp import exp6_info_geometry as e6
from exp import exp7_natural_gradient as e7
from src import config as cfg
from src.sabr import strike_grid, vega_weights
from src.sabr_calibration import (
    Chart,
    beta_range_within,
    descend,
    direction_theta,
    fit_fixed_beta,
    levenberg_marquardt,
    profile_beta_curve,
    smile,
    walk_to_deviation,
    weighted_rms_bp,
)

THETA0 = np.array(cfg.EXP6_THETA0)
K13 = strike_grid(*cfg.EXP6_K_RANGE, cfg.EXP6_N_STRIKES)
W13 = vega_weights(1.0, K13, 1.0, smile(THETA0, 1.0, K13, 1.0))


def test_walk_reaches_target_deviation_exactly():
    v = np.array([0.006, 0.906, 0.158, -0.392])
    ref = smile(THETA0, 1.0, K13, 1.0)
    for sign in (-1.0, 1.0):
        w = walk_to_deviation(THETA0, v, sign, 5.0, 1.0, K13, 1.0, W13, 0.999)
        assert w.reached and w.deviation_bp == pytest.approx(5.0, abs=1e-6)
        assert weighted_rms_bp(smile(THETA0 + sign * w.t * v, 1.0, K13, 1.0), ref, W13) == pytest.approx(5.0, abs=1e-6)


def test_profile_is_zero_at_true_beta_and_range_helper():
    betas = np.linspace(0.0, 0.99, 34)
    betas[np.argmin(np.abs(betas - 0.6))] = 0.6
    curve = profile_beta_curve(THETA0, betas, 1.0, K13, 1.0, W13, 0.999)
    assert curve[np.argmin(np.abs(betas - 0.6))] < 1e-6
    lo, hi = beta_range_within(betas, curve, 5.0)
    assert lo < 0.6 < hi
    assert np.interp(lo, betas, curve) == pytest.approx(5.0, abs=0.3)
    ref = smile(THETA0, 1.0, K13, 1.0)
    p, err = fit_fixed_beta(0.3, ref, 1.0, K13, 1.0, W13, np.array([0.25, 0.5, -0.4]), 0.999)
    assert err == pytest.approx(curve[np.argmin(np.abs(betas - 0.3))], rel=1e-3)


def test_exp6_table5_matches_paper_ranges():
    t5 = e6.table5(THETA0, K13, step=0.05)
    r5, r10 = t5["rows"]["5.0"], t5["rows"]["10.0"]
    assert (r5["soft_beta_lo"], r5["soft_beta_hi"]) == pytest.approx(cfg.PAPER_EXP6["beta_range_soft"][5.0], abs=2e-3)
    assert (r10["soft_beta_lo"], r10["soft_beta_hi"]) == pytest.approx(
        cfg.PAPER_EXP6["beta_range_soft"][10.0], abs=2e-3
    )
    assert r5["soft_dev_at_paper_beta_limit_bp"] == pytest.approx(11.9, abs=0.1)
    assert r5["profile_beta_lo"] == pytest.approx(0.316, abs=5e-3)
    assert r5["profile_beta_hi"] == pytest.approx(0.871, abs=5e-3)


def test_exp6_geometry_checks():
    assert e6.derivative_check(THETA0, K13)["max_rel_disagreement"] < 1e-9
    rows = e6.soft_scan(THETA0, K13)
    assert all(0.96 < r["share_vega"] < 0.98 for r in rows)
    jt = e6.multi_tenor(THETA0, K13)
    assert all(r["cond_joint"] < min(r["cond_single"]) for r in jt)
    r7 = e6.remark7(cfg.EXP6_REMARK7_N_GRID)
    assert r7[0]["n_negative"] == 761 and r7[0]["min_density"] == pytest.approx(-1.14, abs=5e-3)


def test_exp6_smoke(tmp_path):
    res = e6.main(quick=True, out_dir=tmp_path)
    assert (tmp_path / "exp6_info_geometry_quick.json").exists()
    assert all(r["cosine"] > 0.99 for r in res["fisher_cosines"])


@pytest.fixture(scope="module")
def problem():
    return e7.make_problem()


def test_loss_gradient_matches_finite_differences(problem):
    loss, _, _ = problem
    th = np.array([0.22, 0.5, 0.45, -0.3])
    g, G = loss.grad_metric(th)
    num = np.array([(loss.loss(th + h) - loss.loss(th - h)) / (2e-6) for h in np.eye(4) * 1e-6])
    assert np.allclose(g, num, rtol=1e-5, atol=1e-6)
    assert np.all(np.linalg.eigvalsh(G) > 0)


def test_chart_roundtrip_and_jacobian():
    ch = Chart("log_artanh")
    th = np.array([0.2, 0.4, 0.7, -0.3])
    assert np.allclose(ch.to_theta(ch.from_theta(th)), th)
    h = 1e-7
    num = np.stack(
        [
            (ch.to_theta(ch.from_theta(th) + h * e) - ch.to_theta(ch.from_theta(th) - h * e)) / (2 * h)
            for e in np.eye(4)
        ],
        1,
    )
    assert np.allclose(num, ch.jac(th), atol=1e-7)


def test_natural_gradient_is_chart_invariant_gradient_is_not(problem):
    loss, theta0, _ = problem
    inv = e7.invariance(loss, theta0, 30, 0.1)
    assert inv["natural"]["max_abs_cos_dev"] < 1e-10
    assert inv["natural"]["max_abs_ratio_dev"] < 1e-8
    assert inv["gradient"]["cos_min"] < 0.999
    assert inv["gradient"]["cos_mean"] > 0.9


def test_direction_matches_plain_formulas(problem):
    loss, _, _ = problem
    th = np.array([0.22, 0.5, 0.45, -0.3])
    g, G = loss.grad_metric(th)
    native = Chart("native")
    assert np.allclose(direction_theta(g, G, native, th, "gradient"), -g)
    assert np.allclose(direction_theta(g, G, native, th, "natural"), -np.linalg.solve(G, g))


def test_optimisers_reach_same_minimum_natural_gradient_beats_gradient(problem):
    loss, theta0, clean = problem
    start = np.array(cfg.EXP7_START)
    lam = 1e-5 * np.linalg.eigvalsh(loss.grad_metric(start)[1])[-1]
    nat = descend(loss, start, Chart("native"), "natural", damping=lam, ftol=1e-12, max_iter=500)
    lm = levenberg_marquardt(loss, start, Chart("native"), 1e-12, 1e-12, 1e-12)
    gd = descend(loss, start, Chart("native"), "gradient", ftol=1e-6, max_iter=2000)
    assert nat.loss == pytest.approx(lm.loss, rel=1e-8)
    assert lm.iterations < nat.iterations < gd.iterations
    assert gd.history[-1] < gd.history[0] and all(np.diff(gd.history) <= 1e-12)
    assert np.linalg.norm(nat.theta - theta0) < 0.05


def test_exp7_smoke(tmp_path):
    res = e7.main(quick=True, out_dir=tmp_path)
    assert (tmp_path / "exp7_natural_gradient_quick.json").exists()
    assert res["headline"]["native"]["lm"]["iterations"] < 20
