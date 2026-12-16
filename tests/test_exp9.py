"""Tests of experiment 9: the beta = 1 identity and a smoke run of the experiment."""

import json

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
    assert res["fig4c"].pct_chord.min() > 0.0
