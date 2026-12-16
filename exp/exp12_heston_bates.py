"""Experiment 12: Heston vs Bates joint calibration to multi-tenor FX smiles (paper Sec. 9.4, Table 9).

Per pair-day all quotes of the required tenors (5 per tenor) are fitted jointly (unweighted RMS in vol) by Heston
(v0, kappa, theta, xi, rho) and Bates (+ lam, mu_j, delta_j). Diagnostics: fit quality, Feller violations, soft directions of
the smile-sensitivity metric, jump-parameter identifiability, kappa profiling and stationary-curvature spreads.
Run: python -m exp.exp12_heston_bates [--full] [--quick]
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from data.data_loader import load_fx_smiles  # noqa: E402
from src import config as cfg  # noqa: E402
from src import heston_bates_fit as hb  # noqa: E402

log = logging.getLogger("exp12")
RESULTS = Path(__file__).resolve().parents[1] / "results"
BP = hb.BP
SOFT_NAMES = hb.HESTON_NAMES


def load_smiles() -> pd.DataFrame:
    """Cached daily FX smiles (all pairs and tenors) through data.data_loader."""
    smiles, _ = load_fx_smiles(cfg.EXP12_PAIRS, cfg.EXP12_LOAD_TENORS, cfg.EXP12_START, cfg.EXP12_END, freq="daily",
                               download=False)
    return smiles


def select_pair_days(smiles: pd.DataFrame, tenors: tuple[str, ...], max_days: int | None) -> pd.DataFrame:
    """Pair-days (pair, date) having every required tenor, sorted by (pair, date); systematic thinning to max_days if set."""
    sub = smiles[smiles["tenor"].isin(tenors)]
    have = sub.groupby(["pair", "date"])["tenor"].nunique()
    days = have[have == len(tenors)].reset_index()[["pair", "date"]].sort_values(["pair", "date"]).reset_index(drop=True)
    return days.iloc[systematic_indices(len(days), max_days)].reset_index(drop=True) if max_days else days


def systematic_indices(n: int, n_max: int | None) -> np.ndarray:
    """Evenly spaced indices (deterministic) of at most n_max out of n items, all if n <= n_max."""
    if n_max is None or n <= n_max:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, n_max)).astype(int))


def stratified_subsample(days: pd.DataFrame, n_max: int) -> set[tuple[str, pd.Timestamp]]:
    """Systematic sample of at most n_max pair-days over the list ordered by (pair, year, date): proportional by pair and year."""
    order = days.assign(year=days["date"].dt.year).sort_values(["pair", "year", "date"]).reset_index(drop=True)
    pick = order.iloc[systematic_indices(len(order), n_max)]
    return set(zip(pick["pair"], pick["date"]))


def build_tasks(smiles: pd.DataFrame, tenors: tuple[str, ...], days: pd.DataFrame, kappa_set: set, ridge_set: set) -> list[dict]:
    """One calibration task per pair-day: its rows of the required tenors and the profile flags."""
    sub = smiles[smiles["tenor"].isin(tenors)].set_index(["pair", "date"]).sort_index()
    tasks = []
    for pair, date in zip(days["pair"], days["date"]):
        tasks.append({"pair": pair, "date": date, "rows": sub.loc[(pair, date)].reset_index(),
                      "kappa": (pair, date) in kappa_set, "ridge": (pair, date) in ridge_set})
    return tasks


def quote_flags(res: hb.FitResult, q: hb.Quotes) -> dict:
    """Fit-quality fields shared by both models (bp units)."""
    return {"rms_bp": res.rms / BP, "rms_tenor_bp": (res.rms_per_tenor(q) / BP).tolist(),
            "inside_tol": hb.inside_tolerance(res.resid, q),
            "inside_sens": hb.inside_tolerance(res.resid, q, cfg.EXP12_TOL_SENSITIVITY_BP * BP),
            "rms_ref_bp": hb.reference_rms(res.params, q) / BP}


def heston_record(res: hb.FitResult, q: hb.Quotes) -> dict:
    """Heston fit summary: quality, Feller ratio, soft-direction shares, curvature diagnostics."""
    eig, shares = hb.soft_direction(res.params, q)
    v0, xi = res.params[0], res.params[3]
    return quote_flags(res, q) | {
        "params": res.params.tolist(), "feller": hb.feller_ratio(res.params), "soft_shares": shares.tolist(),
        "soft_cond": float(eig[-1] / max(eig[0], 1e-300)), "log_spread": hb.curvature_log_spread(res.params),
        "k_v0": float(-xi**2 / (2.0 * v0)),
    }


def bates_record(res: hb.FitResult, q: hb.Quotes) -> dict:
    """Bates fit summary: quality, bound flags, jump variance share."""
    p = res.params
    return quote_flags(res, q) | {
        "params": p.tolist(), "on_bound_ld": hb.on_bound(p, (5, 7)), "on_bound_lam": hb.on_bound(p, (5,)),
        "on_bound_delta": hb.on_bound(p, (7,)), "on_bound_any": hb.on_bound(p, (5, 6, 7)),
        "jump_share": hb.jump_variance_share(p),
    }


def kappa_profile(q: hb.Quotes, best: np.ndarray) -> dict:
    """Refit at fixed kappa on the log grid; per grid point RMS and the tolerance criteria (max abs error and RMS)."""
    grid = np.geomspace(hb.LOWER[1], hb.UPPER[1], cfg.EXP12_KAPPA_GRID_N)
    fits = hb.profile_fixed(q, best, 1, grid)
    tight = cfg.EXP12_TOL_PROFILE_BP * BP
    return {
        "rms_bp": [f.rms / BP for f in fits],
        "all_in_tol": [hb.inside_tolerance(f.resid, q) for f in fits],
        "all_in_10bp": [hb.inside_tolerance(f.resid, q, tight) for f in fits],
        "rms_in_tol": [f.rms <= float(np.median(q.tol)) for f in fits],
        "rms_in_10bp": [f.rms <= tight for f in fits],
    }


def ridge_profile(q: hb.Quotes, best: hb.FitResult) -> dict:
    """Refit at fixed delta_j on a log grid; returns the best fit plus (rms, lam, mu_j, delta_j) per grid point."""
    fits = [best] + hb.profile_fixed(q, best.params, 7, np.array(cfg.EXP12_DELTA_GRID), rescale_ridge=True)
    return {"rms_bp": [f.rms / BP for f in fits], "params": [f.params.tolist() for f in fits]}


def calibrate_task(task: dict) -> dict:
    """Calibrate one pair-day: Heston, Bates warm-started from it, optional kappa and ridge profiles."""
    rows = task["rows"].sort_values("T")
    q = hb.quotes_from_rows(rows)
    heston = hb.fit_heston(q)
    bates = hb.fit_bates(q, heston.params)
    out = {"pair": task["pair"], "date": task["date"], "tenors": rows["tenor"].tolist(), "tol_bp": (q.tol / BP).tolist(),
           "heston": heston_record(heston, q), "bates": bates_record(bates[0], q)}
    if task["kappa"]:
        out["kappa_profile"] = kappa_profile(q, heston.params)
    if task["ridge"]:
        out["ridge"] = ridge_profile(q, bates[0])
    return out


def run_tasks(tasks: list[dict], n_workers: int) -> list[dict]:
    """Calibrate all tasks, in worker processes when n_workers > 1."""
    if n_workers <= 1:
        return [calibrate_task(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(calibrate_task, tasks, chunksize=1))


def _col(records: list[dict], model: str, key: str) -> np.ndarray:
    return np.array([r[model][key] for r in records])


def fit_table(records: list[dict], set_name: str, tenors: tuple[str, ...], model: str) -> list[dict]:
    """Table 9 rows of one model on one pair-day set: RMS per tenor and pooled, tolerance shares, pricer consistency."""
    n = len(records)
    paper_rms = cfg.PAPER_EXP12_HESTON_RMS_BP if model == "heston" else cfg.PAPER_EXP12_BATES_RMS_BP
    paper_in = cfg.PAPER_EXP12_HESTON_INSIDE_TOL if model == "heston" else cfg.PAPER_EXP12_BATES_INSIDE_TOL
    per_tenor = np.array([r[model]["rms_tenor_bp"] for r in records])
    rows = [(f"median_rms_bp_{t}", float(np.median(per_tenor[:, i])), paper_rms.get(t, np.nan)) for i, t in enumerate(tenors)]
    rows += [
        ("median_rms_bp_pooled_tenor_level", float(np.median(per_tenor)), paper_rms["pooled"]),
        ("median_rms_bp_pair_day_level", float(np.median(_col(records, model, "rms_bp"))), np.nan),
        ("mean_rms_bp_pair_day_level", float(np.mean(_col(records, model, "rms_bp"))), np.nan),
        ("share_inside_tol_proxy_all_quotes", float(np.mean(_col(records, model, "inside_tol"))), paper_in),
        (f"share_inside_{cfg.EXP12_TOL_SENSITIVITY_BP:g}bp_all_quotes", float(np.mean(_col(records, model, "inside_sens"))), np.nan),
        ("median_tol_proxy_bp", float(np.median(np.concatenate([r["tol_bp"] for r in records]))), np.nan),
        ("max_abs_rms_diff_vs_reference_cos_bp",
         float(np.max(np.abs(_col(records, model, "rms_bp") - _col(records, model, "rms_ref_bp")))), np.nan),
    ]
    return [{"set": set_name, "model": model, "metric": m, "measured": v, "paper": p, "n": n} for m, v, p in rows]


def heston_diagnostics(records: list[dict], set_name: str) -> list[dict]:
    """Feller ratio and soft-direction rows of the Heston fits."""
    feller = _col(records, "heston", "feller")
    shares = np.array([r["heston"]["soft_shares"] for r in records])
    paper = cfg.PAPER_EXP12_SOFT_SHARES
    rows = [("feller_ratio_median", float(np.median(feller)), cfg.PAPER_EXP12_FELLER_MEDIAN),
            ("feller_violating_share", float(np.mean(feller < 1.0)), cfg.PAPER_EXP12_FELLER_VIOLATING),
            ("soft_direction_cond_median", float(np.median(_col(records, "heston", "soft_cond"))), np.nan)]
    rows += [(f"soft_share_median_{name}", float(np.median(shares[:, i])), paper.get(name, np.nan))
             for i, name in enumerate(SOFT_NAMES)]
    rows += [("kappa_on_bound_share", float(np.mean([hb.on_bound(np.array(r["heston"]["params"]), (1,)) for r in records])), np.nan)]
    return [{"set": set_name, "model": "heston", "metric": m, "measured": v, "paper": p, "n": len(records)} for m, v, p in rows]


def bates_diagnostics(records: list[dict], set_name: str) -> list[dict]:
    """Jump-parameter rows of the Bates fits."""
    rows = [("lam_delta_on_bound_share", float(np.mean(_col(records, "bates", "on_bound_ld"))), cfg.PAPER_EXP12_BATES_ON_BOUND),
            ("lam_on_bound_share", float(np.mean(_col(records, "bates", "on_bound_lam"))), np.nan),
            ("delta_on_bound_share", float(np.mean(_col(records, "bates", "on_bound_delta"))), np.nan),
            ("any_jump_param_on_bound_share", float(np.mean(_col(records, "bates", "on_bound_any"))), np.nan),
            ("jump_variance_share_median", float(np.median(_col(records, "bates", "jump_share"))), cfg.PAPER_EXP12_JUMP_VAR_SHARE)]
    return [{"set": set_name, "model": "bates", "metric": m, "measured": v, "paper": p, "n": len(records)} for m, v, p in rows]


def kappa_summary(records: list[dict]) -> dict:
    """Kappa profile: mean share of the grid within tolerance (all quotes / RMS criterion) and RMS degradation."""
    prof = [r["kappa_profile"] for r in records if "kappa_profile" in r]
    if not prof:
        return {}
    share = lambda key: np.array([np.mean(p[key]) for p in prof])  # noqa: E731
    best = np.array([min(r["heston"]["rms_bp"], min(r["kappa_profile"]["rms_bp"])) for r in records if "kappa_profile" in r])
    rms = np.array([p["rms_bp"] for p in prof])
    return {
        "n_pair_days": len(prof),
        "grid_share_all_quotes_in_tol_proxy": {"mean": float(share("all_in_tol").mean()), "median": float(np.median(share("all_in_tol")))},
        "grid_share_all_quotes_in_10bp": {"mean": float(share("all_in_10bp").mean()), "median": float(np.median(share("all_in_10bp")))},
        "grid_share_rms_in_tol_proxy": {"mean": float(share("rms_in_tol").mean()), "median": float(np.median(share("rms_in_tol")))},
        "grid_share_rms_in_10bp": {"mean": float(share("rms_in_10bp").mean()), "median": float(np.median(share("rms_in_10bp")))},
        "median_rms_over_best_by_grid": (np.median(rms / best[:, None], axis=0)).tolist(),
        "kappa_grid": np.geomspace(hb.LOWER[1], hb.UPPER[1], cfg.EXP12_KAPPA_GRID_N).tolist(),
    }


def ridge_summary(records: list[dict]) -> dict:
    """Ridge check: spread of log(lam delta^2) vs log lam, log delta and log jump variance among near-optimal profile fits."""
    stats = []
    for r in records:
        if "ridge" not in r:
            continue
        rms, par = np.array(r["ridge"]["rms_bp"]), np.array(r["ridge"]["params"])
        near = par[rms <= rms.min() + cfg.EXP12_NEAR_OPT_BP]
        if len(near) < 3:
            continue
        lam, mu, dl = near[:, 5], near[:, 6], near[:, 7]
        stats.append([len(near), np.std(np.log(lam * dl**2)), np.std(np.log(lam)), np.std(np.log(dl)),
                      np.std(np.log(lam * (mu**2 + dl**2)))])
    if not stats:
        return {}
    s = np.array(stats)
    return {"n_pair_days_with_ge3_near_optimal": len(s), "median_n_near_optimal": float(np.median(s[:, 0])),
            "median_std_log_lam_delta2": float(np.median(s[:, 1])), "median_std_log_lam": float(np.median(s[:, 2])),
            "median_std_log_delta": float(np.median(s[:, 3])), "median_std_log_jump_variance": float(np.median(s[:, 4])),
            "share_ridge_tighter_than_lam_and_delta": float(np.mean((s[:, 1] < s[:, 2]) & (s[:, 1] < 2 * s[:, 3]))),
            "near_optimal_window_bp": cfg.EXP12_NEAR_OPT_BP}


def curvature_summary(records: list[dict]) -> dict:
    """Spearman correlations of the stationary curvature spread with the Heston misfit, and of K(v0) with the 1M RMS."""
    spread = _col(records, "heston", "log_spread")
    rms = _col(records, "heston", "rms_bp")
    k0 = _col(records, "heston", "k_v0")
    err_1m = np.array([r["heston"]["rms_tenor_bp"][0] for r in records])
    pairs = np.array([r["pair"] for r in records])
    rho = lambda a, b: float(spearmanr(a, b).statistic)  # noqa: E731
    out = {"spearman_spread_vs_rms_pooled": rho(spread, rms), "spearman_k_v0_vs_1M_rms": rho(k0, err_1m),
           "log10_spread_median": float(np.median(spread) / np.log(10)),
           "log10_spread_q25_q75": (np.quantile(spread, [0.25, 0.75]) / np.log(10)).tolist(),
           "per_pair": {}}
    for pair in sorted(set(pairs)):
        m = pairs == pair
        if m.sum() >= 4:
            out["per_pair"][pair] = {"n": int(m.sum()), "spearman_spread_vs_rms": rho(spread[m], rms[m])}
    return out


def validation_summary() -> dict:
    """COS vs Gil-Pelaez max relative call-price error over the validation cases (run and reference settings)."""
    settings = {"production": (hb.COS_N, hb.COS_L), "reference": (cfg.EXP12_COS_N_REFERENCE, cfg.EXP12_COS_L_REFERENCE)}
    return {name: [hb.cos_vs_gil_pelaez(c, n, w) for c in cfg.EXP12_VALIDATION_CASES] for name, (n, w) in settings.items()}


def plot_curvature(records: list[dict], kappa: dict, curv: dict, path: Path) -> None:
    """Curvature diagnostics: spread vs misfit, Feller ratios, K(v0) vs 1M error, kappa profile."""
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    pairs = np.array([r["pair"] for r in records])
    spread, rms = _col(records, "heston", "log_spread") / np.log(10), _col(records, "heston", "rms_bp")
    for pair in sorted(set(pairs)):
        m = pairs == pair
        ax[0, 0].scatter(spread[m], rms[m], s=12, label=f"{pair} (n={m.sum()})")
        ax[1, 0].scatter(-_col(records, "heston", "k_v0")[m], np.array([r["heston"]["rms_tenor_bp"][0] for r in records])[m], s=12)
    ax[0, 0].set(xscale="symlog", yscale="log", xlabel="log10 curvature spread K(v_lo)/K(v_hi) = v_hi/v_lo (1%-99% band)",
                 ylabel="Heston RMS (bp)", title=f"Spearman {curv['spearman_spread_vs_rms_pooled']:.2f} (paper 0.37)")
    ax[0, 0].legend(fontsize=7)
    feller = _col(records, "heston", "feller")
    ax[0, 1].hist(np.log10(feller), bins=30)
    ax[0, 1].axvline(0.0, color="k", lw=1)
    ax[0, 1].set(xlabel="log10 Feller ratio 2 kappa theta / xi^2", ylabel="pair-days",
                 title=f"median {np.median(feller):.2f} (paper 0.47); violating {np.mean(feller < 1):.0%}")
    ax[1, 0].set(xscale="log", yscale="log", xlabel="|K(v0)| = xi^2 / (2 v0)", ylabel="1M RMS (bp)",
                 title=f"Spearman K(v0) vs 1M RMS {curv['spearman_k_v0_vs_1M_rms']:.2f} (paper -0.04)")
    if kappa:
        ax[1, 1].plot(kappa["kappa_grid"], kappa["median_rms_over_best_by_grid"], "o-")
        ax[1, 1].set(xscale="log", yscale="log", xlabel="fixed kappa", ylabel="median RMS / best RMS",
                     title=f"kappa profile ({kappa['n_pair_days']} pair-days)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_set(smiles: pd.DataFrame, tenors: tuple[str, ...], days: pd.DataFrame, n_profile: int, n_ridge: int,
            n_workers: int) -> list[dict]:
    """Calibrate every pair-day of one tenor set; profiles run on stratified subsamples of the set."""
    kappa_set = stratified_subsample(days, n_profile) if n_profile else set()
    ridge_set = stratified_subsample(days, n_ridge) if n_ridge else set()
    return run_tasks(build_tasks(smiles, tenors, days, kappa_set, ridge_set), n_workers)


def main(full: bool = False, quick: bool = False, out_dir: Path = RESULTS) -> dict:
    """Run the experiment; writes exp12_table9.csv, exp12_summary.json, exp12_curvature.png (+ _quick suffix when quick)."""
    t0 = time.time()
    smiles = load_smiles()
    main_tenors, extra_tenors = cfg.EXP12_TENOR_SETS
    max_days = cfg.EXP12_MAX_PAIR_DAYS_PAPER if full else cfg.EXP12_MAX_PAIR_DAYS_RUN
    days_main, days_extra = (select_pair_days(smiles, t, max_days) for t in (main_tenors, extra_tenors))
    n_prof = cfg.EXP12_N_PROFILE_PAPER if full else cfg.EXP12_N_PROFILE_RUN
    n_ridge = cfg.EXP12_N_RIDGE_PAPER if full else cfg.EXP12_N_RIDGE_RUN
    if quick:
        n = cfg.EXP12_QUICK_PAIR_DAYS
        days_main, days_extra, n_prof, n_ridge = days_main.head(n), days_extra.head(n), 1, 1
    log.info("pair-days: %s %d, %s %d; profiles %d / %d", main_tenors, len(days_main), extra_tenors, len(days_extra), n_prof, n_ridge)
    rec_main = run_set(smiles, main_tenors, days_main, n_prof, n_ridge, cfg.EXP12_N_WORKERS)
    t_main = time.time() - t0
    rec_extra = run_set(smiles, extra_tenors, days_extra, 0, 0, cfg.EXP12_N_WORKERS)
    rows = []
    for name, tenors, rec in (("+".join(main_tenors), main_tenors, rec_main), ("+".join(extra_tenors), extra_tenors, rec_extra)):
        rows += fit_table(rec, name, tenors, "heston") + fit_table(rec, name, tenors, "bates")
        rows += heston_diagnostics(rec, name) + bates_diagnostics(rec, name)
    table = pd.DataFrame(rows)
    kappa, ridge, curv = kappa_summary(rec_main), ridge_summary(rec_main), curvature_summary(rec_main)
    res = {
        "config": {"full": full, "quick": quick, "tenor_sets": [list(main_tenors), list(extra_tenors)], "cos_n": hb.COS_N,
                   "cos_l": hb.COS_L, "n_workers": cfg.EXP12_N_WORKERS, "tolerance": "tol_proxy of each smile at every quote",
                   "n_pair_days": {"main": len(rec_main), "extra": len(rec_extra)},
                   "n_per_pair_main": {p: int(c) for p, c in pd.Series([r["pair"] for r in rec_main]).value_counts().items()}},
        "table9": table.to_dict(orient="records"), "kappa_profile": kappa, "ridge": ridge, "curvature": curv,
        "pricer_validation_max_rel_price_error": validation_summary(),
        "runtime_s": {"main_set": t_main, "total": time.time() - t0},
    }
    suffix = "_quick" if quick else ""
    out_dir.mkdir(exist_ok=True)
    table.to_csv(out_dir / f"exp12_table9{suffix}.csv", index=False)
    (out_dir / f"exp12_summary{suffix}.json").write_text(json.dumps(res, indent=1, default=float))
    plot_curvature(rec_main, kappa, curv, out_dir / f"exp12_curvature{suffix}.png")
    res["runtime_s"]["total"] = time.time() - t0
    report(res, table)
    return res


def report(res: dict, table: pd.DataFrame) -> None:
    """Print measured vs paper numbers."""
    print("\n=== Experiment 12: Heston vs Bates, measured vs paper (Table 9) ===")
    print("config:", json.dumps(res["config"]))
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    for key in ("kappa_profile", "ridge", "curvature"):
        print(f"\n{key}: {json.dumps(res[key], default=float)}")
    k = res["kappa_profile"]
    if k:
        print(f"kappa profile grid share in tolerance: tol_proxy {k['grid_share_all_quotes_in_tol_proxy']['mean']:.2f} "
              f"(paper {cfg.PAPER_EXP12_KAPPA_GRID_INSIDE['bid_ask']}), 10 bp {k['grid_share_all_quotes_in_10bp']['mean']:.2f} "
              f"(paper {cfg.PAPER_EXP12_KAPPA_GRID_INSIDE['10bp']})")
    print(f"\npricer validation: {json.dumps(res['pricer_validation_max_rel_price_error'])}")
    print(f"runtime {res['runtime_s']['total']:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="paper-size settings (larger profile subsamples)")
    ap.add_argument("--quick", action="store_true", help="tiny slice for smoke runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    main(full=args.full, quick=args.quick)
