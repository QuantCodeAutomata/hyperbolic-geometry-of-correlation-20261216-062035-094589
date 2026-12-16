"""Experiment 13: maturity structure of the skew, power law vs lambda-SABR (paper Sec. 9.4, Figure 6d).

Per day and tenor a beta = 1 SABR is fitted to the five quotes, the skew is S_T = rho_T nu_T / 2; on days where the three
skews share a sign both S(T) = c T^-gamma and S(T) = a h(lambda T) are fitted in log|S| space (one degree of freedom).
Main run: strictly aligned 1M/3M/6M days (deviation from the paper's 1M/3M/1Y); the 1M/3M/1Y days are reported as extra.
Run: python -m exp.exp13_skew_term_structure [--full] [--quick]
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
from scipy.stats import wilcoxon  # noqa: E402

from data.data_loader import load_fx_smiles  # noqa: E402
from src import config as cfg  # noqa: E402
from src.skew_term_structure import (  # noqa: E402
    aligned_days,
    compare_families,
    fit_smiles,
    same_sign,
    skew_panel,
    synthetic_skews,
)

log = logging.getLogger("exp13")
RESULTS = Path(__file__).resolve().parents[1] / "results"
ALL_TENORS = ("1M", "3M", "6M", "1Y")
QUOTE_COLUMNS = ["atm", "rr25", "bf25", "rr10", "bf10", "F", "T"]


def load_smiles() -> tuple[pd.DataFrame, int]:
    """Daily smiles of all pairs at 1M/3M/6M/1Y through data.data_loader (cached raw bars, no download).

    Rows with a missing quote or forward are dropped; returns (smiles, number of dropped rows).
    """
    smiles, _ = load_fx_smiles(cfg.EXP13_PAIRS, list(ALL_TENORS), cfg.EXP13_START, cfg.EXP13_END, freq="daily", download=False)
    clean = smiles.dropna(subset=QUOTE_COLUMNS)
    return clean, len(smiles) - len(clean)


def day_comparison(fits: pd.DataFrame, tenors: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(panel of all aligned days, per-day family comparison on the same-sign days with pair/date columns)."""
    panel = skew_panel(fits, tenors)
    if panel.empty:
        return panel, panel
    skews = panel[[f"skew_{t}" for t in tenors]].to_numpy()
    keep = panel[same_sign(skews)].reset_index(drop=True)
    cmp = compare_families(keep[[f"T_{t}" for t in tenors]].to_numpy(), keep[[f"skew_{t}" for t in tenors]].to_numpy())
    return panel, pd.concat([keep[["pair", "date"]], cmp], axis=1)


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided paired Wilcoxon p-value (NaN if all differences vanish)."""
    d = a - b
    return float(wilcoxon(a, b).pvalue) if np.any(d != 0) else float("nan")


def summarize(panel: pd.DataFrame, cmp: pd.DataFrame, tenors: tuple[str, ...]) -> dict:
    """Aggregate statistics of one tenor triple (no dates)."""
    out: dict = {"tenors": list(tenors), "n_aligned_days": int(len(panel)), "n_same_sign_days": int(len(cmp))}
    out["median_rms_bp_aligned"] = {t: float(panel[f"rms_bp_{t}"].median()) for t in tenors} if len(panel) else {}
    if cmp.empty:
        return out
    out |= {
        "power_win_share": float(cmp["power_wins"].mean()),
        "median_log_rmse": {"power": float(cmp["rmse_power"].median()), "lambda_sabr": float(cmp["rmse_lambda"].median())},
        "wilcoxon_p": safe_wilcoxon(cmp["rmse_power"].to_numpy(), cmp["rmse_lambda"].to_numpy()),
        "gamma": {"q25": float(cmp.gamma.quantile(0.25)), "median": float(cmp.gamma.median()), "q75": float(cmp.gamma.quantile(0.75))},
        "hurst_H_median": float(0.5 - cmp.gamma.median()),
        "lambda_median": float(cmp.lam.median()),
        "lambda_share_at_bound": float(cmp.lam_at_bound.mean()),
    }
    return out


def by_pair_table(cmp: pd.DataFrame) -> pd.DataFrame:
    """Rows = pair (+ pooled): sample size, power-law win share, median gamma, median log-RMSEs and the paper's values."""
    rows = []
    for pair in [*cfg.EXP13_PAIRS, "pooled"]:
        g = cmp if pair == "pooled" else cmp[cmp["pair"] == pair]
        n = len(g)
        rows.append({
            "pair": pair,
            "n_days": n,
            "power_win_share": g["power_wins"].mean() if n else np.nan,
            "paper_power_win_share": cfg.PAPER_EXP13_PAIR_WIN_SHARE.get(pair, cfg.PAPER_EXP13_POWER_WIN_SHARE),
            "median_gamma": g["gamma"].median() if n else np.nan,
            "paper_median_gamma": cfg.PAPER_EXP13_PAIR_GAMMA.get(pair, cfg.PAPER_EXP13_GAMMA_POOLED[1]),
            "median_log_rmse_power": g["rmse_power"].median() if n else np.nan,
            "median_log_rmse_lambda_sabr": g["rmse_lambda"].median() if n else np.nan,
        })
    return pd.DataFrame(rows)


def synthetic_validation(rng: np.random.Generator, n: int) -> dict:
    """Noise-free curves from each family: parameter recovery and the winner of the comparison."""
    T = np.tile(np.asarray(cfg.EXP13_SYNTH_T), (n, 1))
    out = {}
    for kind in ("power", "lambda"):
        skews, truth = synthetic_skews(kind, n, cfg.EXP13_SYNTH_T, rng)
        res = compare_families(T, skews)
        if kind == "power":
            out[kind] = {"power_win_share": float(res.power_wins.mean()), "max_abs_gamma_error": float(np.abs(res.gamma - truth.gamma).max()),
                         "max_log_rmse_power": float(res.rmse_power.max())}
        else:
            out[kind] = {"power_win_share": float(res.power_wins.mean()), "max_rel_lambda_error": float(np.abs(res.lam / truth.lam - 1).max()),
                         "max_rel_a_error": float(np.abs(res.a / truth.a - 1).max()), "max_log_rmse_lambda": float(res.rmse_lambda.max())}
    return out


def plot_fig6d(cmp: pd.DataFrame, path: Path) -> None:
    """Figure 6d: per-day log-RMSE of both families (left) and fitted gamma by pair (right)."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for pair, g in cmp.groupby("pair"):
        ax[0].scatter(g.rmse_lambda, g.rmse_power, s=14, label=f"{pair} ({len(g)})")
    lim = [max(cmp[["rmse_power", "rmse_lambda"]].to_numpy().min(), 1e-4), cmp[["rmse_power", "rmse_lambda"]].to_numpy().max() * 1.2]
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set(xscale="log", yscale="log", xlabel="log-RMSE lambda-SABR", ylabel="log-RMSE power law",
              title="Per-day fit error (below diagonal: power law wins)")
    ax[0].legend(fontsize=7)
    pairs = [p for p in cfg.EXP13_PAIRS if (cmp["pair"] == p).any()]
    ax[1].boxplot([cmp.loc[cmp["pair"] == p, "gamma"] for p in pairs], tick_labels=pairs, showfliers=False)
    ax[1].set(ylabel="gamma", title="Fitted power-law exponent by pair")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def median_rms_all_rows(fits: pd.DataFrame) -> dict[str, float]:
    """Median SABR fit RMS (bp) per tenor over all available smiles (not only aligned days)."""
    return {t: float(fits.loc[fits["tenor"] == t, "rms_bp"].median()) for t in ALL_TENORS}


def main(full: bool = False, quick: bool = False, out_dir: Path = RESULTS) -> dict:
    """Run the experiment; writes exp13_summary.json, exp13_by_pair.csv, exp13_fig6d.png (+ _quick suffix when quick)."""
    t0 = time.time()
    smiles, n_dropped = load_smiles()
    t_load = time.time() - t0
    main_rows = aligned_days(smiles, cfg.EXP13_TENORS)
    extra_rows = aligned_days(smiles, cfg.EXP13_TENORS_EXTRA)
    if quick:
        keep = main_rows[["pair", "date"]].drop_duplicates().head(cfg.EXP13_QUICK_DAYS)
        main_rows = main_rows.merge(keep, on=["pair", "date"])
        extra_rows = extra_rows.iloc[0:0]
    fit_input = main_rows if quick else smiles if full else pd.concat([main_rows, extra_rows]).drop_duplicates(["pair", "date", "tenor"])
    fits = fit_smiles(fit_input)
    t_fit = time.time() - t0 - t_load
    log.info("fitted %d smiles in %.0f s", len(fits), t_fit)
    panel, cmp = day_comparison(fits, cfg.EXP13_TENORS)
    res = {
        "config": {"pairs": cfg.EXP13_PAIRS, "tenors": list(cfg.EXP13_TENORS), "lambda_bounds": list(cfg.EXP13_LAMBDA_BOUNDS),
                   "full": full, "quick": quick, "maturity_source": "column T of the smile table",
                   "metric": "RMS of log|S| residuals over the three maturities"},
        "n_smiles_loaded": int(len(smiles)),
        "n_rows_dropped_missing_quote_or_forward": n_dropped,
        "main": summarize(panel, cmp, cfg.EXP13_TENORS),
        "synthetic_validation": synthetic_validation(np.random.default_rng(cfg.EXP13_SEED), 20 if quick else cfg.EXP13_SYNTH_DAYS),
    }
    if len(extra_rows):
        res["extra_1M_3M_1Y"] = summarize(*day_comparison(fits, cfg.EXP13_TENORS_EXTRA), cfg.EXP13_TENORS_EXTRA)
    if full:
        res["median_rms_bp_all_smiles"] = median_rms_all_rows(fits)
    res["runtime_s"] = {"load": t_load, "fits": t_fit, "total": time.time() - t0}
    suffix = "_quick" if quick else ""
    out_dir.mkdir(exist_ok=True)
    by_pair = by_pair_table(cmp)
    by_pair.to_csv(out_dir / f"exp13_by_pair{suffix}.csv", index=False)
    if len(cmp):
        plot_fig6d(cmp, out_dir / f"exp13_fig6d{suffix}.png")
    res["runtime_s"]["total"] = time.time() - t0
    (out_dir / f"exp13_summary{suffix}.json").write_text(json.dumps(res, indent=1))
    report(res, by_pair)
    return res


def report(res: dict, by_pair: pd.DataFrame) -> None:
    """Print measured vs paper numbers."""
    m = res["main"]
    print("\n=== Experiment 13: skew maturity structure, measured vs paper (Sec. 9.4) ===")
    print(f"tenors {m['tenors']} (paper 1M/3M/1Y); aligned pair-days {m['n_aligned_days']} (paper {cfg.PAPER_EXP13_N_DAYS}); "
          f"same-sign {m['n_same_sign_days']} (paper {cfg.PAPER_EXP13_N_SAME_SIGN})")
    print("median SABR fit RMS (bp), aligned days:", {k: round(v, 2) for k, v in m["median_rms_bp_aligned"].items()},
          "paper", cfg.PAPER_EXP13_MEDIAN_RMS_BP)
    if "median_rms_bp_all_smiles" in res:
        print("median SABR fit RMS (bp), all smiles:", {k: round(v, 2) for k, v in res["median_rms_bp_all_smiles"].items()})
    if "power_win_share" in m:
        print(f"power law lower log-RMSE: {m['power_win_share']:.3f} (paper {cfg.PAPER_EXP13_POWER_WIN_SHARE})")
        ml = m["median_log_rmse"]
        print(f"median log-RMSE power {ml['power']:.4f} (paper {cfg.PAPER_EXP13_MEDIAN_LOG_RMSE['power']}), "
              f"lambda-SABR {ml['lambda_sabr']:.4f} (paper {cfg.PAPER_EXP13_MEDIAN_LOG_RMSE['lambda_sabr']})")
        print(f"Wilcoxon p {m['wilcoxon_p']:.2e} (paper {cfg.PAPER_EXP13_WILCOXON_P:.0e}); lambda at search bound: "
              f"{m['lambda_share_at_bound']:.2f}, median lambda {m['lambda_median']:.2f}/yr")
        g = m["gamma"]
        print(f"gamma median {g['median']:.3f} IQR [{g['q25']:.3f}, {g['q75']:.3f}] (paper {cfg.PAPER_EXP13_GAMMA_POOLED[1]}, "
              f"IQR {cfg.PAPER_EXP13_GAMMA_POOLED[0]}-{cfg.PAPER_EXP13_GAMMA_POOLED[2]}); H = 1/2 - gamma = {m['hurst_H_median']:.3f}")
    print(by_pair.round(3).to_string(index=False))
    if "extra_1M_3M_1Y" in res:
        e = res["extra_1M_3M_1Y"]
        print(f"extra 1M/3M/1Y: aligned {e['n_aligned_days']}, same-sign {e['n_same_sign_days']}, "
              f"power win share {e.get('power_win_share')}, median gamma {e.get('gamma', {}).get('median')}")
    print("synthetic validation:", json.dumps(res["synthetic_validation"]))
    print(f"runtime {res['runtime_s']['total']:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also fit all smiles for the all-sample fit RMS per tenor")
    ap.add_argument("--quick", action="store_true", help="tiny slice for smoke runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    main(full=args.full, quick=args.quick)
