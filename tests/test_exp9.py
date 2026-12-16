"""Tests of experiment 9: the beta = 1 identity and a smoke run of the experiment."""

import json

import numpy as np
import pytest

from exp import exp9_sabr_asymptotics as exp9


def test_geometric_smile_equals_leading_hagan_at_beta_one() -> None:
    res = exp9.run_identity()
    assert res["max_diff_bp"] < 1e-8


def test_quick_run_writes_all_outputs(tmp_path) -> None:
    res = exp9.main(["--quick", "--out-dir", str(tmp_path)])
    for name in ("exp9_summary.json", "exp9_fig4a.csv", "exp9_fig4b.csv", "exp9_fig4c.csv", "exp9_fig4d.csv", "exp9_rho0.csv",
                 "exp9_fig4a.png", "exp9_fig4b.png", "exp9_fig4c.png", "exp9_fig4d.png"):
        assert (tmp_path / name).exists(), name
    summary = json.loads((tmp_path / "exp9_summary.json").read_text())
    assert summary["identity"]["max_diff_bp"] < 1e-8
    assert abs(summary["fig4d"]["total_mass_tau_0.5"] - 1.0) < 1e-9
    assert res["fig4c"].pct_length.min() > 0.0


def test_path_deviation_is_zero_on_the_geodesic_and_scaled_by_the_metric() -> None:
    from src import config as cfg
    from src.sabr_mc import ConditionedPath, geodesic_path

    a, nu, rho, T = cfg.EXP9_FIG4C_ALPHA, cfg.EXP9_FIG4C_NU, cfg.EXP9_FIG4C_RHO, 1.0
    s = np.sqrt(1.0 - rho**2)
    eta_T = 0.45
    t = np.linspace(0.0, T, 50)
    gx, gy = geodesic_path((-rho * a / nu / s, a / nu), ((cfg.EXP9_FIG4C_LOGM - rho * eta_T) / s, eta_T), t / T)
    on = exp9.path_deviation(ConditionedPath(t, gx, gy, 1.0, 1), eta_T, T)
    assert on["rms"] < 1e-12
    off = exp9.path_deviation(ConditionedPath(t, gx, gy + 0.01 * np.sin(np.pi * t / T), 1.0, 1), eta_T, T)
    assert off["rms"] == pytest.approx(off["rms_xi_eta"] / (nu * 0.45) / 1.0, rel=0.3)
    assert off["pct_length"] == pytest.approx(100.0 * off["rms"] / off["length"])
