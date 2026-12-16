"""Tests of experiment 13 (skew maturity structure, paper Sec. 9.4)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from exp import exp13_skew_term_structure as exp13
from src import config as cfg
from src.skew_term_structure import lambda_sabr_skew, power_law_skew

TENORS = cfg.EXP13_TENORS
T3 = np.array(cfg.EXP13_SYNTH_T)


def synthetic_fits(kind: str, n_per_pair: int) -> pd.DataFrame:
    """Per-smile fit table (the output format of fit_smiles) whose skews follow one family exactly."""
    rng = np.random.default_rng(5)
    rows = []
    for pair in ("EURUSD", "USDJPY"):
        for i in range(n_per_pair):
            if kind == "power":
                S = power_law_skew(T3, -0.1 * rng.uniform(0.5, 2), rng.uniform(0.1, 0.5))
            else:
                S = lambda_sabr_skew(T3, -rng.uniform(0.1, 0.3), rng.uniform(1, 10))
            for tenor, T, s in zip(TENORS, T3, S):
                rows.append({"date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i), "pair": pair, "tenor": tenor,
                             "T": T, "skew": s, "rms_bp": 2.0})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("kind, expected_share", [("power", 1.0), ("lambda", 0.0)])
def test_pipeline_picks_generating_family(kind: str, expected_share: float) -> None:
    panel, cmp = exp13.day_comparison(synthetic_fits(kind, 6), TENORS)
    assert len(panel) == len(cmp) == 12
    assert cmp["power_wins"].mean() == expected_share
    summary = exp13.summarize(panel, cmp, TENORS)
    assert summary["power_win_share"] == expected_share
    assert summary["median_rms_bp_aligned"] == {t: 2.0 for t in TENORS}


def test_mixed_sign_days_are_dropped() -> None:
    fits = synthetic_fits("power", 3)
    fits.loc[(fits.pair == "EURUSD") & (fits.tenor == "6M") & (fits.date == fits.date.min()), "skew"] *= -1
    panel, cmp = exp13.day_comparison(fits, TENORS)
    assert len(panel) == 6 and len(cmp) == 5


def test_by_pair_table_rows_are_pairs_without_dates() -> None:
    _, cmp = exp13.day_comparison(synthetic_fits("power", 4), TENORS)
    tab = exp13.by_pair_table(cmp).set_index("pair")
    assert tab.index.tolist() == [*cfg.EXP13_PAIRS, "pooled"]
    assert tab.loc["pooled", "n_days"] == 8
    assert tab.loc["AUDUSD", "n_days"] == 0 and np.isnan(tab.loc["AUDUSD", "median_gamma"])
    assert tab.loc["EURUSD", "power_win_share"] == 1.0


def test_synthetic_validation_shows_comparison_is_informative() -> None:
    v = exp13.synthetic_validation(np.random.default_rng(0), 15)
    assert v["power"]["power_win_share"] == 1.0 and v["power"]["max_abs_gamma_error"] < 1e-10
    assert v["lambda"]["power_win_share"] == 0.0 and v["lambda"]["max_rel_lambda_error"] < 1e-6


@pytest.mark.market_data
def test_main_quick_smoke(tmp_path: Path) -> None:
    res = exp13.main(quick=True, out_dir=tmp_path)
    assert res["main"]["n_aligned_days"] == cfg.EXP13_QUICK_DAYS
    assert (tmp_path / "exp13_by_pair_quick.csv").exists() and (tmp_path / "exp13_fig6d_quick.png").exists()
    assert json.loads((tmp_path / "exp13_summary_quick.json").read_text())["config"]["quick"]
