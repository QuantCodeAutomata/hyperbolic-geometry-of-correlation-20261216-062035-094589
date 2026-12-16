"""Tests of experiment 11 (curvature choice of the market, paper Sec. 9.3)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from exp import exp11_curvature_market as exp11
from src import config as cfg
from src.fx_smile import quotes_from_vol_function
from src.p_family_fit import smile_from_params

F, T = 1.1, 1.0 / 12.0


def synthetic_smiles(p_true: float, n: int) -> pd.DataFrame:
    """Smile rows (quotes in the loader format) generated from the p-family itself with random parameters."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        s0, nu_eff, rho = rng.uniform(0.06, 0.1), rng.uniform(0.8, 2.0), rng.uniform(-0.5, 0.0)
        vol_fn = lambda K: smile_from_params(s0, nu_eff, rho, p_true, np.log(K / F))  # noqa: E731
        rows.append({"date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=7 * i), "pair": "EURUSD",
                     **quotes_from_vol_function(vol_fn, F, T), "F": F, "T": T, "tol_proxy": 3e-3})
    return pd.DataFrame(rows)


def test_pipeline_identifies_generating_exponent() -> None:
    fits = exp11.fit_smiles(synthetic_smiles(1.5, 4), cfg.EXP11_P_GRID)
    rms = exp11.rms_matrix(fits, cfg.EXP11_P_GRID)
    assert np.all(rms[:, cfg.EXP11_P_GRID.index(1.5)] < 1e-3)
    tab = exp11.table8(rms, cfg.EXP11_P_GRID)
    assert tab.loc[tab.p == 1.5, "best_share"].item() == 1.0
    assert tab.best_share.sum() == pytest.approx(1.0)
    ind = exp11.indistinguishability(rms, fits["tol_bp"].to_numpy())
    assert 0.0 <= ind["all_p_within_0.5bp_of_best"] <= ind["all_p_within_1.0bp_of_best"] <= 1.0


def test_wilcoxon_and_per_pair_shapes() -> None:
    fits = exp11.fit_smiles(synthetic_smiles(0.0, 8), cfg.EXP11_P_GRID)
    rms = exp11.rms_matrix(fits, cfg.EXP11_P_GRID)
    w = exp11.paired_wilcoxon(rms, cfg.EXP11_P_GRID)
    assert set(w) == {"p0_vs_p1", "p1_vs_p2", "p0_vs_p05"}
    assert w["p0_vs_p1"] < 0.05
    assert exp11.per_pair(fits, cfg.EXP11_P_GRID)["EURUSD"]["best_p"] == 0.0


@pytest.mark.market_data
def test_main_quick_smoke(tmp_path: Path) -> None:
    res = exp11.main(quick=True, out_dir=tmp_path)
    assert res["all"]["n_smiles"] >= 1
    assert res["p1_closed_form_max_rel_error"] < 2e-5
    assert (tmp_path / "exp11_table8_quick.csv").exists()
    assert (tmp_path / "exp11_fig6c_quick.png").exists()
    assert json.loads((tmp_path / "exp11_summary_quick.json").read_text())["config"]["quick"]
