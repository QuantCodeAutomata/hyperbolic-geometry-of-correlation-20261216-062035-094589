"""Smoke test of experiment 8 with tiny settings."""

import json
from pathlib import Path

from exp import exp8_curvature_taxonomy as exp8


def test_exp8_quick_smoke(tmp_path: Path) -> None:
    res = exp8.main(quick=True, out_dir=tmp_path)
    assert res["K_v0"] == -1.125
    for name in ("exp8_summary.json", "exp8_table6.csv", "exp8_fig2d.png", "exp8_fig3a.png"):
        assert (tmp_path / name).exists()
    assert json.loads((tmp_path / "exp8_summary.json").read_text())["K_v0"] == -1.125
