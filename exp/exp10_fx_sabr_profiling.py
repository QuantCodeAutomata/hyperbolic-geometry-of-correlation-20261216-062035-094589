"""Experiment 10: FX SABR calibration and beta identifiability profiling (paper Sec. 9.1-9.2, Table 7, Fig. 5c-d).

Method part (default): FX delta-strike machinery and beta profiling on synthetic inputs.
Market part (--market): beta = 1 fits and beta profiles of FX-ETF option smiles (the OTC bid/ask quotes of the paper
are not available; the per-smile noise proxy replaces the bid-ask tolerance).
Run: python -m exp.exp10_fx_sabr_profiling [--full] [--quick] [--market]
"""

import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.data_loader import load_fx_smiles  # noqa: E402
from src import config as cfg  # noqa: E402
from src import fx_market_fit as fmf  # noqa: E402
from src.fx_smile import (  # noqa: E402
    BP,
    five_point_smile,
    forward_delta,
    fit_sabr_beta1,
    profile_beta,
    quotes_from_vol_function,
    strike_from_forward_delta,
)
from src.sabr import hagan_implied_vol, strike_grid  # noqa: E402

log = logging.getLogger("exp10")
RESULTS = Path(__file__).resolve().parents[1] / "results"


def delta_roundtrip(n: int, seed: int) -> dict:
    """strike(delta) -> delta round trip on random (delta, vol, F, T) cases, calls and puts."""
    rng = np.random.default_rng(seed)
    err = 0.0
    for _ in range(n):
        F, T, sigma = rng.uniform(0.5, 150.0), rng.uniform(0.05, 5.0), rng.uniform(0.03, 0.6)
        is_call = bool(rng.integers(2))
        delta = rng.uniform(0.02, 0.98) * (1.0 if is_call else -1.0)
        K = strike_from_forward_delta(delta, sigma, F, T, is_call)
        err = max(err, abs(forward_delta(K, sigma, F, T, is_call) - delta))
    return {"n_cases": n, "max_abs_delta_error": err}


def five_point_calibration() -> dict:
    """SABR (beta = 1) smile -> market quotes -> five-point strikes/vols -> beta = 1 fit recovers the parameters."""
    F, T = cfg.EXP10_FX_FORWARD, cfg.EXP10_FX_T
    a, b, n, r = cfg.EXP10_FX_THETA
    quotes = quotes_from_vol_function(lambda K: hagan_implied_vol(K, F, T, a, b, n, r), F, T)
    strikes, vols = five_point_smile(
        quotes["atm"], quotes["rr25"], quotes["bf25"], quotes["rr10"], quotes["bf10"], F, T
    )
    model_vols = hagan_implied_vol(strikes, F, T, a, b, n, r)
    params, rms = fit_sabr_beta1(strikes, vols, F, T)
    return {
        "quotes": quotes,
        "strikes": strikes.tolist(),
        "max_vol_mismatch_bp": float(np.max(np.abs(vols - model_vols)) / BP),
        "true_params": [a, n, r],
        "fitted_params": params.tolist(),
        "fit_rms_bp": rms / BP,
        "max_param_error": float(np.max(np.abs(params - np.array([a, n, r])))),
    }


def synthetic_profile(quick: bool) -> dict:
    """Profile the experiment-6 synthetic 13-strike smile: shares of beta grid points within tolerances."""
    theta = np.array(cfg.EXP10_SYNTH_THETA)
    T = cfg.EXP10_SYNTH_T
    K = strike_grid(*cfg.EXP10_SYNTH_K_RANGE, cfg.EXP10_SYNTH_N_STRIKES)
    vols = hagan_implied_vol(K, 1.0, T, *theta)
    prof = profile_beta(K, vols, 1.0, T, np.linspace(0.0, 1.0, cfg.EXP10_BETA_GRID_SIZE))
    shares = {str(tol): prof.share_within(tol * BP) for tol in cfg.EXP10_TOLERANCES_BP}
    return {
        "beta": prof.beta.tolist(),
        "rms_bp": (prof.rms / BP).tolist(),
        "rho": prof.rho.tolist(),
        "nu2T": prof.nu2T.tolist(),
        "shares": shares,
    }


def load_market_smiles() -> pd.DataFrame:
    """All cached FX-ETF smiles (pairs x tenors of the configuration), one row per (date, pair, tenor)."""
    smiles, _ = load_fx_smiles(
        cfg.EXP10_PAIRS, cfg.EXP10_TENORS, cfg.EXP10_START, cfg.EXP10_END, freq="daily", download=False
    )
    return smiles


def _limit(smiles: pd.DataFrame, n: int | None) -> pd.DataFrame:
    """Evenly spaced subset of n smiles (smoke runs)."""
    if n is None or n >= len(smiles):
        return smiles
    return smiles.iloc[np.linspace(0, len(smiles) - 1, n).astype(int)].reset_index(drop=True)


def coverage(raw: pd.DataFrame, fit_set: pd.DataFrame, prof_set: pd.DataFrame) -> list[dict]:
    """Smile counts per pair and tenor: raw daily rows, weekly (fit) and monthly (profile) subsamples."""
    keys = ["pair", "tenor"]
    table = pd.concat(
        {"n_daily": raw.groupby(keys).size(), "n_weekly": fit_set.groupby(keys).size(), "n_monthly": prof_set.groupby(keys).size()},
        axis=1,
    ).fillna(0).astype(int)  # fmt: skip
    return table.reset_index().to_dict("records")


def fit_summary(fits: pd.DataFrame) -> dict:
    """Beta = 1 fit statistics (paper Sec. 9.1): median RMS, share within tolerance at all five points, median tolerance."""
    sens = fits["max_abs_res_bp"] <= cfg.EXP10_MEDIAN_TOL_BP
    return {
        "n": int(len(fits)),
        "median_rms_bp": float(fits["rms_bp"].median()),
        "mean_rms_bp": float(fits["rms_bp"].mean()),
        "share_within_tol_proxy": float(fits["within_tol"].mean()),
        "share_within_29bp": float(sens.mean()),
        "median_tol_bp": float(fits["tol_bp"].median()),
        "median_tol_proxy_over_rms": float((fits["tol_bp"] / fits["rms_bp"].clip(lower=1e-6)).median()),
    }


def nu2T_summary(fits: pd.DataFrame) -> dict:
    """nu^2 T of the beta = 1 fits by tenor (paper Sec. 9.2, Fig. 5d): median, 99th percentile, share above the threshold."""

    def stats(x: pd.Series) -> dict:
        return {
            "n": int(len(x)),
            "median": float(x.median()),
            "q99": float(x.quantile(cfg.EXP10_NU2T_QUANTILE)),
            "share_above": float((x > cfg.EXP10_NU2T_THRESHOLD).mean()),
        }

    out = {"all": stats(fits["nu2T"])}
    out |= {str(t): stats(g["nu2T"]) for t, g in fits.groupby("tenor")}
    return out


def _share_row(prof: dict, tolerance: str | float, label: str, tenor: str, tol_bp: float | None = None) -> dict:
    ok, all_ok = fmf.indistinguishable(prof, tolerance, tol_bp)
    rho = prof["rho"]
    return {
        "tolerance": label, "tenor": tenor, "n_smiles": int(len(all_ok)),
        "share_all_betas": float(all_ok.mean()), "share_grid_points": float(ok.mean()),
        "median_rho_beta0": float(np.median(rho[:, 0])), "median_rho_beta1": float(np.median(rho[:, -1])),
    }  # fmt: skip


def profile_table(prof: dict, synth: dict) -> pd.DataFrame:
    """Table 7: share of smiles with all 11 betas within tolerance, per tolerance and tenor (rows), with paper values."""
    specs = [("bid_ask_proxy", "per_point", None), ("29bp_per_point", "per_point", cfg.EXP10_MEDIAN_TOL_BP)]
    specs += [(f"{t:g}bp", t, None) for t in (10.0, 5.0, 2.0)]
    tenors = ["all"] + [t for t in cfg.EXP10_TENORS if (prof["meta"]["tenor"] == t).any()]
    rows = []
    for label, tol, tol_bp in specs:
        for tenor in tenors:
            sub = prof if tenor == "all" else fmf.subset(prof, (prof["meta"]["tenor"] == tenor).to_numpy())
            row = _share_row(sub, tol, label, tenor, tol_bp)
            paper_key = "bid_ask" if label == "bid_ask_proxy" else tol
            row["paper_share_all_betas"] = cfg.PAPER_EXP10_PROFILE_SHARES.get(paper_key, np.nan) if tenor == "all" else np.nan
            synth_key = cfg.EXP10_MEDIAN_TOL_BP if label == "29bp_per_point" else tol
            row["synthetic_share"] = synth["shares"].get(str(synth_key), np.nan) if tenor == "all" else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def plot_fig5c(table: pd.DataFrame, prof: dict, path: Path) -> None:
    """Fig. 5c: share of smiles with all betas within tolerance by tenor (left), median RMS profile over beta (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    tenors = [t for t in table["tenor"].unique() if t != "all"]
    labels = list(table["tolerance"].unique())
    w = 0.8 / max(len(tenors), 1)
    for i, t in enumerate(tenors):
        sub = table[table["tenor"] == t].set_index("tolerance").loc[labels]
        ax1.bar(np.arange(len(labels)) + i * w, sub["share_all_betas"], w, label=f"{t} (n={sub['n_smiles'].iloc[0]})")
    ax1.set_xticks(np.arange(len(labels)) + 0.4 - w / 2, labels, rotation=20)
    ax1.set(ylabel="share of smiles, all 11 betas within tolerance", ylim=(0, 1.02), title="by tenor")
    ax1.legend()
    for t in tenors:
        m = (prof["meta"]["tenor"] == t).to_numpy()
        ax2.plot(prof["beta"], np.median(prof["rms_bp"][m], axis=0), "o-", label=f"{t}")
    ax2.set(xlabel=r"$\beta$", ylabel="median RMS (bp)", title="RMS profile over beta")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_fig5d(fits: pd.DataFrame, path: Path) -> None:
    """Fig. 5d: distribution of nu^2 T of the beta = 1 fits by tenor with the 1.25 threshold."""
    fig, ax = plt.subplots(figsize=(6, 4))
    top = float(fits["nu2T"].quantile(0.999))
    bins = np.linspace(0, max(top, cfg.EXP10_NU2T_THRESHOLD * 1.1), cfg.EXP10_HIST_BINS)
    for t, g in fits.groupby("tenor"):
        ax.hist(g["nu2T"].clip(upper=bins[-1]), bins=bins, histtype="step", density=True, label=f"{t} (n={len(g)})")
    ax.axvline(cfg.EXP10_NU2T_THRESHOLD, color="k", ls="--", label=f"{cfg.EXP10_NU2T_THRESHOLD}")
    ax.set(xlabel=r"$\nu^2 T$ of the $\beta=1$ fit", ylabel="density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main_market(quick: bool = False, out_dir: Path = RESULTS, smiles: pd.DataFrame | None = None) -> dict:
    """Market part: weekly beta = 1 fits, monthly beta profiles, nu^2 T; writes results/exp10_market_*.{csv,json,png}."""
    t0 = time.time()
    raw = load_market_smiles() if smiles is None else smiles
    n = cfg.EXP10_QUICK_SMILES if quick else None
    fit_set = _limit(fmf.first_per_period(raw, cfg.EXP10_FIT_FREQ), n)
    prof_set = _limit(fmf.first_per_period(raw, cfg.EXP10_PROFILE_FREQ), n)
    fits = fmf.fit_beta1(fit_set)
    prof = fmf.profile_smiles(prof_set)
    synth = synthetic_profile(quick)
    table = profile_table(prof, synth)
    res = {
        "data": "FX-ETF option smiles (not the OTC bid/ask quotes of the paper); tolerance = tol_proxy",
        "pairs_without_rows": [p for p in cfg.EXP10_PAIRS if p not in set(raw["pair"])],
        "rows_dropped_without_forward": int(raw["F"].isna().sum()),
        "coverage": coverage(raw, fit_set, prof_set),
        "fit_beta1": fit_summary(fits),
        "fit_beta1_by_tenor": {str(t): fit_summary(g) for t, g in fits.groupby("tenor")},
        "profile": {
            "n": int(len(prof_set)),
            "table": table.to_dict("records"),
            "median_rho_beta0_beta1": [float(np.median(prof["rho"][:, 0])), float(np.median(prof["rho"][:, -1]))],
        },
        "nu2T": nu2T_summary(fits),
        "synthetic_shares": synth["shares"],
        "quick": quick,
    }  # fmt: skip
    res["runtime_s"] = time.time() - t0
    out_dir.mkdir(exist_ok=True)
    sfx = "_quick" if quick else ""
    table.to_csv(out_dir / f"exp10_market_table7{sfx}.csv", index=False)
    (out_dir / f"exp10_market_summary{sfx}.json").write_text(json.dumps(res, indent=1))
    plot_fig5c(table, prof, out_dir / f"exp10_fig5c{sfx}.png")
    plot_fig5d(fits, out_dir / f"exp10_fig5d{sfx}.png")
    summarize_market(res)
    return res


def summarize_market(res: dict) -> None:
    """Print measured vs paper numbers of the market part."""
    f, pr = res["fit_beta1"], res["profile"]
    print("\n=== Experiment 10 (market, FX-ETF smiles): measured vs paper ===")
    print(f"pairs without any smile: {res['pairs_without_rows']}")
    print(f"beta=1 fits: n={f['n']} (paper {cfg.PAPER_EXP10_N_FIT}); median RMS {f['median_rms_bp']:.2f} bp "
          f"(paper {cfg.PAPER_EXP10_MEDIAN_RMS_BP}); within proxy tolerance {f['share_within_tol_proxy']:.3f} "
          f"(paper {cfg.PAPER_EXP10_FIT_WITHIN_TOL}); within 29 bp {f['share_within_29bp']:.3f}; "
          f"median tolerance {f['median_tol_bp']:.1f} bp (paper {cfg.PAPER_EXP10_MEDIAN_TOL_BP})")  # fmt: skip
    print(f"beta profiles: n={pr['n']} (paper {cfg.PAPER_EXP10_N_PROFILE}); share of smiles with all 11 betas within tolerance")
    for r in pr["table"]:
        if r["tenor"] == "all":
            print(f"  {r['tolerance']:>14}: {r['share_all_betas']:.3f} (grid points {r['share_grid_points']:.3f}); "
                  f"paper {r['paper_share_all_betas']:.3f}; synthetic {r['synthetic_share']:.2f}")  # fmt: skip
    rho0, rho1 = pr["median_rho_beta0_beta1"]
    print(f"median rho at beta=0/1: {rho0:.3f} / {rho1:.3f} (paper {cfg.PAPER_EXP10_RHO_BETA0_BETA1})")
    for t, s in res["nu2T"].items():
        print(f"nu^2 T {t}: n={s['n']} median {s['median']:.2f} (paper {cfg.PAPER_EXP10_NU2T_MEDIAN.get(t, '-')}), "
              f"q99 {s['q99']:.2f} (paper {cfg.PAPER_EXP10_NU2T_Q99_RANGE}), share>{cfg.EXP10_NU2T_THRESHOLD} "
              f"{s['share_above']:.4f} (paper {cfg.PAPER_EXP10_NU2T_SHARE_ABOVE})")  # fmt: skip
    print(f"market runtime {res['runtime_s']:.1f} s")


def main(full: bool = False, quick: bool = False, out_dir: Path = RESULTS) -> dict:
    """Run the data-independent checks; writes results/exp10_fx_sabr_profiling.json."""
    t0 = time.time()
    res: dict = {
        "market_data_portion": "NOT RUN: FX market smiles are not available; the market results of the paper "
        "(Table on FX pairs) are not reproduced. Only the method is implemented and tested on "
        "synthetic inputs.",
        "config": {
            "synthetic_theta": list(cfg.EXP10_SYNTH_THETA),
            "T": cfg.EXP10_SYNTH_T,
            "tolerances_bp": list(cfg.EXP10_TOLERANCES_BP),
            "beta_grid_size": cfg.EXP10_BETA_GRID_SIZE,
            "quick": quick,
            "full": full,
        },
    }
    res["delta_roundtrip"] = delta_roundtrip(30 if quick else cfg.EXP10_ROUNDTRIP_CASES, cfg.EXP10_SEED)
    res["five_point_calibration"] = five_point_calibration()
    res["synthetic_profile"] = synthetic_profile(quick)
    res["runtime_s"] = time.time() - t0
    summarize(res)
    out_dir.mkdir(exist_ok=True)
    (out_dir / ("exp10_fx_sabr_profiling_quick.json" if quick else "exp10_fx_sabr_profiling.json")).write_text(
        json.dumps(res, indent=1)
    )
    return res


def summarize(res: dict) -> None:
    """Print measured vs paper numbers."""
    print("\n=== Experiment 10 (method-only): measured vs paper ===")
    print(res["market_data_portion"])
    print(
        f"strike<->delta round trip: max |delta error| {res['delta_roundtrip']['max_abs_delta_error']:.1e} over "
        f"{res['delta_roundtrip']['n_cases']} cases"
    )
    f = res["five_point_calibration"]
    print(
        f"five-point construction: max vol mismatch {f['max_vol_mismatch_bp']:.1e} bp, beta=1 fit recovers "
        f"(alpha, nu, rho) with max error {f['max_param_error']:.1e}, fit RMS {f['fit_rms_bp']:.1e} bp"
    )
    for tol, share in res["synthetic_profile"]["shares"].items():
        print(
            f"synthetic 13-strike smile, share within {tol} bp: {share:.2f} "
            f"(paper {cfg.PAPER_EXP10_SYNTH_SHARES[float(tol)]:.2f})"
        )
    print(f"runtime {res['runtime_s']:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="paper settings (default run already uses them)")
    ap.add_argument("--quick", action="store_true", help="fewer round-trip cases for smoke runs")
    ap.add_argument("--market", action="store_true", help="also run the FX-ETF market part (Table 7, Fig. 5c-d)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    main(full=args.full, quick=args.quick)
    if args.market:
        main_market(quick=args.quick)
