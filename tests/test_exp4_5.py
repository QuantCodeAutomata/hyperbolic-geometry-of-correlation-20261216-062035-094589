"""Tests of experiments 4 (SPD(2) shape space) and 5 (geodesic vs linear stress interpolation)."""

import numpy as np
import pytest

from exp import exp4_spd2_shape as e4
from exp import exp5_stress_interpolation as e5
from src import config, spd


def test_eq18_symbolic_and_curvature() -> None:
    res = e4.symbolic_metric()
    assert res["metric_matches_eq18"]
    assert res["shape_gauss_curvature"] == "-1/2" and res["shape_curvature_half_trace_normalisation"] == "-1"


def test_eq18_finite_differences() -> None:
    assert e4.finite_difference_metric(np.random.default_rng(0)) < 1e-6


def test_eq19_distance_decomposition() -> None:
    res = e4.distance_decomposition(np.random.default_rng(1), (0.1, 10.0))
    assert res["max_abs_error"] < 1e-11 and res["max_rel_error"] < 1e-12


def test_ray_distance_is_artanh_rho_and_semicircle_is_geodesic() -> None:
    geo = e4.rays_and_semicircles()
    r = geo["rays"]["0.9"]
    assert np.isclose(r["mean_distance"], 1.472219, atol=1e-6) and np.isclose(r["tanh_mean_distance"], 0.9)
    assert r["std_distance"] < 1e-14
    for ray in geo["rays"].values():
        assert ray["max_dev_numeric_minimisation"] < 1e-7 and ray["angle_from_vertical_minus_arcsin_rho"] < 1e-12
    assert geo["semicircle_additivity_error"] < 1e-12


def test_table3_direction_and_determinants() -> None:
    res = e4.swelling_and_table3(config.EXP4_CALM_VOL, config.EXP4_VOL_RATIO, config.EXP4_VOL_DISPERSION,
                                 config.EXP4_CRISIS_START, config.EXP4_CRISIS_DURATION)
    for p, row in res.items():
        assert row["swelling"] > 1.0  # AM >= GM of determinants (log det is concave)
        assert abs(row["karcher"]["det_ratio_to_geometric_mean"] - 1.0) < 1e-9
        assert abs(row["logeuclid"]["det_ratio_to_geometric_mean"] - 1.0) < 1e-9
        assert abs(row["euclid"]["error_pct"]) < 5.0
        assert 15.0 < row["karcher"]["error_pct"] < 45.0 and 15.0 < row["logeuclid"]["error_pct"] < 45.0
    assert abs(res[2]["swelling"] - config.PAPER_EXP4_SWELLING[2]) < 0.1


def test_exp4_smoke(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(e4, "RESULTS", tmp_path)
    monkeypatch.setattr(config, "EXP4_N_PAIRS", 100)
    out = e4.main()
    assert (tmp_path / "exp4_table3.csv").exists() and out["symbolic"]["metric_matches_eq18"]


def test_linear_path_stays_positive_definite_and_geodesic_is_constant_speed() -> None:
    rng = np.random.default_rng(2)
    res = e5.convexity(rng)
    assert res["random_min_ratio_to_endpoint_min"] >= 1.0 - 1e-12 and res["calm_crisis_min_eig_annual"] > 0
    cs = e5.constant_speed(rng)
    assert cs["geodesic_abs_residual_max_over_pairs"] < 1e-10
    for p in config.EXP5_ASSETS:
        assert cs[f"calm_crisis_{p}"]["linear_max_dev_from_identity"] > 0.15
        frac = cs[f"calm_crisis_{p}"]["linear_fraction_at_0.25_0.5_0.75"]
        assert frac[0] > 0.25 and frac[1] > 0.5 and frac[2] > 0.75  # linear path front-loads the distance


def test_paths_lie_on_same_hyperbolic_line() -> None:
    assert e5.collinearity(np.random.default_rng(3)) < 1e-10


def test_logdet_affine_on_geodesic_only() -> None:
    res = e5.logdet_affinity(np.random.default_rng(4))
    assert res["geodesic_max_residual"] < 1e-10 and res["linear_min_residual_over_pairs"] > 1e-3


def test_table4_matches_paper_within_tolerance() -> None:
    tb = e5.table4(config.EXP5_VOL_RATIO, config.EXP5_VOL_DISPERSION)
    assert tb["det_5"]["max_pct"] == pytest.approx(108.0, rel=0.05)
    assert tb["det_2"]["max_pct"] == pytest.approx(66.9, rel=0.08)
    assert tb["var99_5"]["max_pct"] == pytest.approx(36.1, rel=0.05)
    assert tb["minvol_2"]["max_pct"] == pytest.approx(27.2, rel=0.05)
    for key in ("det_2", "det_5"):
        assert tb[key]["fig2b_pct"][0] == pytest.approx(0.0, abs=1e-9) and tb[key]["fig2b_pct"][-1] == pytest.approx(0.0, abs=1e-9)
        assert tb[key]["fig2b_pct"][2] > tb[key]["fig2b_pct"][3]


def test_linear_overstates_geodesic_determinant() -> None:
    t = e5.t_grid()
    d = e5.distortion(*e5.endpoints(5, 2.25, 0.2), t)
    assert np.all(d["det"] >= -1e-9)  # det is concave under linear interpolation of SPD matrices (Minkowski)


def test_remark6_simple_example_is_non_monotone_on_both_paths() -> None:
    ex = e5.simple_example()
    assert ex["both_nonmonotone"]
    res = e5.remark6_search(np.random.default_rng(5), 300)
    assert res["frac_both_nonmonotone"] > 0


def test_exp5_smoke(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(e5, "RESULTS", tmp_path)
    monkeypatch.setattr(config, "EXP5_N_SEARCH", 100)
    out = e5.main()
    assert (tmp_path / "exp5_table4.csv").exists() and (tmp_path / "exp5_fig2a.png").exists() and out["table4"]
