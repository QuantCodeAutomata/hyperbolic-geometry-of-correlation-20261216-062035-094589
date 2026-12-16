"""Tests of the experiment 12 pipeline (Heston vs Bates on FX smiles): selection rules, aggregation, smoke run."""

import json

import numpy as np
import pandas as pd
import pytest

from exp import exp12_heston_bates as ex


def synthetic_smiles() -> pd.DataFrame:
    """Two pair-days of smooth smiles; the second one has no 6M tenor."""
    rows = []
    for pair, date, tenors in (("EURUSD", "2020-01-02", ("1M", "3M", "6M")), ("EURUSD", "2020-02-03", ("1M", "3M"))):
        for tenor, T in zip(tenors, (1 / 12, 0.25, 0.5)):
            rows.append({"date": pd.Timestamp(date), "pair": pair, "tenor": tenor, "T": T, "F": 1.1, "atm": 0.075 + 0.01 * T,
                         "rr25": -0.006, "bf25": 0.002, "rr10": -0.011, "bf10": 0.006, "tol_proxy": 0.002})
    return pd.DataFrame(rows)


def test_systematic_indices_are_deterministic_and_spread() -> None:
    assert ex.systematic_indices(5, None).tolist() == [0, 1, 2, 3, 4]
    assert ex.systematic_indices(5, 10).tolist() == [0, 1, 2, 3, 4]
    idx = ex.systematic_indices(100, 10)
    assert len(idx) == 10 and idx[0] == 0 and idx[-1] == 99
    assert np.array_equal(idx, ex.systematic_indices(100, 10))


def test_select_pair_days_requires_all_tenors() -> None:
    smiles = synthetic_smiles()
    assert len(ex.select_pair_days(smiles, ("1M", "3M"), None)) == 2
    assert len(ex.select_pair_days(smiles, ("1M", "3M", "6M"), None)) == 1
    assert len(ex.select_pair_days(smiles, ("1M", "3M"), 1)) == 1


def test_stratified_subsample_covers_every_pair() -> None:
    days = pd.DataFrame({"pair": ["EURUSD"] * 30 + ["USDJPY"] * 10, "date": pd.date_range("2019-01-01", periods=40)})
    picked = ex.stratified_subsample(days, 8)
    assert len(picked) == 8 and {p for p, _ in picked} == {"EURUSD", "USDJPY"}


def test_calibrate_task_on_smooth_smile_fits_well_and_bates_not_worse() -> None:
    smiles = synthetic_smiles()
    days = ex.select_pair_days(smiles, ("1M", "3M"), None).head(1)
    rec = ex.run_tasks(ex.build_tasks(smiles, ("1M", "3M"), days, set(), set()), 1)[0]
    assert rec["tenors"] == ["1M", "3M"] and len(rec["heston"]["rms_tenor_bp"]) == 2
    assert rec["bates"]["rms_bp"] <= rec["heston"]["rms_bp"] + 1e-3
    assert rec["heston"]["rms_bp"] < 60 and abs(sum(rec["heston"]["soft_shares"]) - 1.0) < 1e-9
    assert rec["heston"]["rms_bp"] == pytest.approx(rec["heston"]["rms_ref_bp"], abs=0.05)


def test_curvature_summary_reproduces_exact_rank_correlations() -> None:
    n = 12
    recs = [{"pair": "EURUSD", "heston": {"log_spread": np.log(s), "rms_bp": 2.0 * s, "k_v0": -1.0 / s, "rms_tenor_bp": [10.0 - s, 1.0]}}
            for s in np.arange(1.0, n + 1)]
    out = ex.curvature_summary(recs)
    assert out["spearman_spread_vs_rms_pooled"] == pytest.approx(1.0)
    assert out["spearman_k_v0_vs_1M_rms"] == pytest.approx(-1.0)
    assert out["per_pair"]["EURUSD"]["n"] == n


@pytest.mark.market_data
def test_exp12_quick_smoke(tmp_path) -> None:
    res = ex.main(quick=True, out_dir=tmp_path)
    assert (tmp_path / "exp12_table9_quick.csv").exists() and (tmp_path / "exp12_curvature_quick.png").exists()
    summary = json.loads((tmp_path / "exp12_summary_quick.json").read_text())
    assert summary["config"]["n_pair_days"]["main"] == res["config"]["n_pair_days"]["main"] > 0
    table = pd.DataFrame(res["table9"])
    pooled = table[(table.metric == "median_rms_bp_pooled_tenor_level") & (table.set == "1M+3M")].set_index("model")["measured"]
    assert 0 < pooled["bates"] <= pooled["heston"] < 100
