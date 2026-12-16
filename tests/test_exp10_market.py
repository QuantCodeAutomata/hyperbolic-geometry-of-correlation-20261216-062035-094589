"""Tests of the FX market calibration and beta profiling (paper Sec. 9.1-9.2) on synthetic smiles, plus a data smoke test."""

import numpy as np
import pandas as pd
import pytest

from exp import exp10_fx_sabr_profiling as e10
from src import fx_market_fit as fmf
from src.fx_smile import BP, quotes_from_vol_function
from src.sabr import hagan_implied_vol

F, T = 1.10, 0.25


def smile_frame(theta: tuple[float, float, float, float], dates: list[str], tol: float = 30 * BP) -> pd.DataFrame:
    """Rows in the load_fx_smiles format built from a Hagan SABR smile theta = (alpha, beta, nu, rho)."""
    q = quotes_from_vol_function(lambda K: hagan_implied_vol(K, F, T, *theta), F, T)
    rows = [{"date": pd.Timestamp(d), "pair": "EURUSD", "tenor": "3M", "F": F, "T": T, "tol_proxy": tol, **q} for d in dates]
    return pd.DataFrame(rows)


def test_hagan_beta1_smile_recovered_and_within_tolerance() -> None:
    theta = (0.08, 1.0, 0.9, -0.25)
    fits = fmf.fit_beta1(smile_frame(theta, ["2020-01-06"]))
    r = fits.iloc[0]
    assert (r["alpha"], r["nu"], r["rho"]) == pytest.approx((theta[0], theta[2], theta[3]), abs=1e-6)
    assert r["rms_bp"] < 1e-4 and r["within_tol"]
    assert r["nu2T"] == pytest.approx(theta[2] ** 2 * T, rel=1e-6)


def test_tolerance_override_flags_misfit() -> None:
    fits = fmf.fit_beta1(smile_frame((0.08, 0.5, 0.9, -0.25), ["2020-01-06"]), tol_bp=1e-6)
    assert fits["max_abs_res_bp"].iloc[0] > 1e-6 and not fits["within_tol"].iloc[0]


def test_profile_of_beta_degenerate_smile() -> None:
    """A beta = 0.5 smile seen through five quotes is fitted by every beta of the grid to well within 1 bp."""
    prof = fmf.profile_smiles(smile_frame((0.08 / 1.1**0.5, 0.5, 0.9, -0.25), ["2020-01-06"]))
    assert prof["rms_bp"].shape == (1, 11) and prof["rms_bp"].max() < 1.0
    ok, all_ok = fmf.indistinguishable(prof, 2.0)
    assert ok.all() and all_ok.all()
    _, all_ok_pp = fmf.indistinguishable(prof, "per_point")
    assert all_ok_pp.all()
    assert prof["rms_bp"][0, 5] < 1e-3  # the generating beta is fitted exactly
    assert np.all(np.diff(prof["rho"][0]) < 0)  # compensating rho becomes more negative as beta grows


def test_misfit_beta_grid_is_detected() -> None:
    """A smile with an inflated 10-delta butterfly is not fitted by any beta: the RMS mask is selective."""
    s = smile_frame((0.08, 1.0, 0.9, -0.25), ["2020-01-06"])
    s["bf10"] += 40 * BP
    prof = fmf.profile_smiles(s)
    ok, all_ok = fmf.indistinguishable(prof, 2.0)
    assert not all_ok.any() and prof["rms_bp"].min() > 2.0


def test_first_per_period_picks_earliest_and_drops_missing_forward() -> None:
    s = smile_frame((0.08, 1.0, 0.9, -0.25), ["2020-01-09", "2020-01-07", "2020-01-14", "2020-02-03", "2020-02-20"])
    s.loc[s["date"] == "2020-02-03", "F"] = np.nan
    weekly = fmf.first_per_period(s, "W")
    assert list(weekly["date"].dt.strftime("%Y-%m-%d")) == ["2020-01-07", "2020-01-14", "2020-02-20"]
    monthly = fmf.first_per_period(s, "M")
    assert list(monthly["date"].dt.strftime("%Y-%m-%d")) == ["2020-01-07", "2020-02-20"]


def test_nu2T_summary_and_profile_table_on_synthetic_set() -> None:
    s = smile_frame((0.08, 1.0, 0.9, -0.25), ["2020-01-06", "2020-02-03"])
    fits = fmf.fit_beta1(s)
    stats = e10.nu2T_summary(fits)
    assert stats["3M"]["median"] == pytest.approx(0.81 * T, rel=1e-5) and stats["3M"]["share_above"] == 0.0
    table = e10.profile_table(fmf.profile_smiles(s), e10.synthetic_profile(quick=True))
    assert {"all", "3M"} <= set(table["tenor"]) and table["share_all_betas"].between(0, 1).all()


@pytest.mark.market_data
def test_market_smoke_through_loader(tmp_path) -> None:
    res = e10.main_market(quick=True, out_dir=tmp_path)
    assert res["pairs_without_rows"] == ["AUDUSD"]
    assert res["fit_beta1"]["n"] == 12 and res["profile"]["n"] == 12
    assert 0 < res["fit_beta1"]["median_rms_bp"] < 50
    table = pd.read_csv(tmp_path / "exp10_market_table7_quick.csv")
    assert not table["tenor"].str.contains("-").any()
    assert (tmp_path / "exp10_fig5c_quick.png").exists() and (tmp_path / "exp10_fig5d_quick.png").exists()
