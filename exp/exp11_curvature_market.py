"""Experiment 11: which curvature does the market choose? (paper Sec. 9.3, Table 8, Figure 6c)

Leading-order geometric smiles of the family d sigma = nu sigma^p dW (beta = 1) are fitted, for p in
{0, 0.5, 1, 1.5, 2}, to 1M FX smiles (ATM, 25d/10d RR and BF; unweighted RMS over the five quotes).
Run: python -m exp.exp11_curvature_market [--full] [--quick]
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
from src.fx_smile import five_point_smile  # noqa: E402
from src.p_family_fit import BP, closed_form_check, fit_all_p  # noqa: E402

log = logging.getLogger("exp11")
RESULTS = Path(__file__).resolve().parents[1] / "results"


def fit_smiles(smiles: pd.DataFrame, p_grid: tuple[float, ...]) -> pd.DataFrame:
    """Fit every smile row for every p; returns one row per smile with rms_bp_p<p> columns and the fitted parameters."""
    rows = []
    for r in smiles.itertuples(index=False):
        strikes, vols = five_point_smile(r.atm, r.rr25, r.bf25, r.rr10, r.bf10, r.F, r.T)
        fits = fit_all_p(np.log(strikes / r.F), vols, p_grid)
        row = {"date": r.date, "pair": r.pair, "tol_bp": r.tol_proxy / BP}
        for p, f in zip(p_grid, fits):
            row |= {f"rms_bp_{p}": f.rms / BP, f"sigma0_{p}": f.sigma0, f"nu_eff_{p}": f.nu_eff, f"rho_{p}": f.rho}
        rows.append(row)
    return pd.DataFrame(rows)


def rms_matrix(fits: pd.DataFrame, p_grid: tuple[float, ...]) -> np.ndarray:
    """(n_smiles, n_p) matrix of RMS in bp."""
    return fits[[f"rms_bp_{p}" for p in p_grid]].to_numpy()


def table8(rms: np.ndarray, p_grid: tuple[float, ...]) -> pd.DataFrame:
    """Median RMS, quartiles, mean and best-fit share per p (rows = p)."""
    best = np.argmin(rms, axis=1)
    return pd.DataFrame(
        {
            "p": p_grid,
            "median_rms_bp": np.median(rms, axis=0),
            "q25_rms_bp": np.quantile(rms, 0.25, axis=0),
            "q75_rms_bp": np.quantile(rms, 0.75, axis=0),
            "mean_rms_bp": rms.mean(axis=0),
            "best_share": [float(np.mean(best == i)) for i in range(len(p_grid))],
            "paper_median_rms_bp": [cfg.PAPER_EXP11_MEDIAN_RMS_BP[p] for p in p_grid],
            "paper_best_share": [cfg.PAPER_EXP11_BEST_SHARE[p] for p in p_grid],
        }
    )


def paired_wilcoxon(rms: np.ndarray, p_grid: tuple[float, ...]) -> dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank p-values p=0 vs 1, p=1 vs 2, p=0 vs 0.5."""
    col = {p: rms[:, i] for i, p in enumerate(p_grid)}
    pairs = {"p0_vs_p1": (0.0, 1.0), "p1_vs_p2": (1.0, 2.0), "p0_vs_p05": (0.0, 0.5)}
    return {k: float(wilcoxon(col[a], col[b]).pvalue) for k, (a, b) in pairs.items()}


def per_pair(fits: pd.DataFrame, p_grid: tuple[float, ...]) -> dict[str, dict]:
    """Per pair: number of smiles, median RMS by p and the p with the lowest median RMS."""
    out = {}
    for pair, g in fits.groupby("pair"):
        med = np.median(rms_matrix(g, p_grid), axis=0)
        out[str(pair)] = {
            "n": int(len(g)),
            "median_rms_bp": dict(zip(map(str, p_grid), med.tolist())),
            "best_p": float(p_grid[int(np.argmin(med))]),
        }
    return out


def indistinguishability(rms: np.ndarray, tol_bp: np.ndarray) -> dict[str, float]:
    """Shares of smiles with all p within the tolerance proxy of the data and within 1 / 0.5 bp of the best p."""
    spread = rms.max(axis=1) - rms.min(axis=1)
    return {
        "all_p_rms_within_tol_proxy": float(np.mean(np.all(rms <= tol_bp[:, None], axis=1))),
        "median_tol_proxy_bp": float(np.median(tol_bp)),
        **{f"all_p_within_{t}bp_of_best": float(np.mean(spread <= t)) for t in cfg.EXP11_NEAR_BEST_BP},
    }


def summarize_subset(fits: pd.DataFrame, p_grid: tuple[float, ...]) -> dict:
    """All aggregate statistics of a set of fitted smiles."""
    rms = rms_matrix(fits, p_grid)
    return {
        "n_smiles": int(len(fits)),
        "table8": table8(rms, p_grid).to_dict(orient="list"),
        "wilcoxon": paired_wilcoxon(rms, p_grid),
        "indistinguishability": indistinguishability(rms, fits["tol_bp"].to_numpy()),
    }


def plot_fig6c(rms: np.ndarray, p_grid: tuple[float, ...], path: Path) -> None:
    """Figure 6c: distribution of the fit RMS by p (box = IQR, line = median)."""
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.boxplot([rms[:, i] for i in range(len(p_grid))], tick_labels=[str(p) for p in p_grid], showfliers=False)
    ax.set_xlabel("p")
    ax.set_ylabel("RMS of five-quote fit (bp)")
    ax.set_title("Fit RMS by exponent p (1M FX-ETF smiles)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_data(freq: str, quick: bool) -> pd.DataFrame:
    """1M smiles through data.data_loader (cached raw bars, no download)."""
    start, end = cfg.EXP11_QUICK_WINDOW if quick else (cfg.EXP11_START, cfg.EXP11_END)
    pairs = cfg.EXP11_PAIRS[:1] if quick else cfg.EXP11_PAIRS
    smiles, _ = load_fx_smiles(pairs, [cfg.EXP11_TENOR], start, end, freq, download=False)
    return smiles


def main(full: bool = False, quick: bool = False, out_dir: Path = RESULTS) -> dict:
    """Run the experiment; writes exp11_table8.csv, exp11_fig6c.png, exp11_summary.json (+ _quick suffix when quick)."""
    t0 = time.time()
    p_grid = cfg.EXP11_P_GRID
    freq = cfg.EXP11_FREQ_PAPER if full else cfg.EXP11_FREQ_RUN
    smiles = load_data(freq, quick)
    t_load = time.time() - t0
    log.info("loaded %d smiles (freq=%s) in %.0f s", len(smiles), freq, t_load)
    fits = fit_smiles(smiles, p_grid)
    res = {
        "config": {"pairs": cfg.EXP11_PAIRS, "tenor": cfg.EXP11_TENOR, "freq": freq, "p_grid": list(p_grid),
                   "window": [cfg.EXP11_START, cfg.EXP11_END], "full": full, "quick": quick},
        "n_per_pair": {k: int(v) for k, v in fits.groupby("pair").size().items()},
        "all": summarize_subset(fits, p_grid),
        "per_pair": per_pair(fits, p_grid),
        "low_noise_half": summarize_subset(fits[fits["tol_bp"] <= fits["tol_bp"].median()], p_grid),
        "p1_closed_form_max_rel_error": closed_form_check(cfg.EXP11_CLOSED_FORM_CASES, cfg.EXP11_CLOSED_FORM_K),
        "runtime_load_s": t_load,
    }
    res["runtime_s"] = time.time() - t0
    suffix = "_quick" if quick else ""
    out_dir.mkdir(exist_ok=True)
    pd.DataFrame(res["all"]["table8"]).to_csv(out_dir / f"exp11_table8{suffix}.csv", index=False)
    plot_fig6c(rms_matrix(fits, p_grid), p_grid, out_dir / f"exp11_fig6c{suffix}.png")
    (out_dir / f"exp11_summary{suffix}.json").write_text(json.dumps(res, indent=1))
    report(res, p_grid)
    return res


def report(res: dict, p_grid: tuple[float, ...]) -> None:
    """Print measured vs paper numbers."""
    a = res["all"]
    t = a["table8"]
    print("\n=== Experiment 11: measured vs paper (Table 8) ===")
    print(f"smiles: {a['n_smiles']} (paper {cfg.PAPER_EXP11_N_SMILES}); per pair {res['n_per_pair']}")
    print("   p | median RMS bp (paper) | IQR bp | best share (paper)")
    for i, p in enumerate(p_grid):
        print(
            f"{p:4} | {t['median_rms_bp'][i]:7.2f} ({t['paper_median_rms_bp'][i]:.2f}) | "
            f"[{t['q25_rms_bp'][i]:.2f}, {t['q75_rms_bp'][i]:.2f}] | "
            f"{t['best_share'][i]:.3f} ({t['paper_best_share'][i]:.3f})"
        )
    for k, v in a["wilcoxon"].items():
        print(f"Wilcoxon {k}: {v:.2e} (paper {cfg.PAPER_EXP11_WILCOXON[k]:.1e})")
    ind = a["indistinguishability"]
    print(
        f"all p within tolerance proxy: {ind['all_p_rms_within_tol_proxy']:.3f} (paper {cfg.PAPER_EXP11_ALL_WITHIN_TOL}); "
        f"median tolerance {ind['median_tol_proxy_bp']:.1f} bp (paper {cfg.PAPER_EXP11_MEDIAN_TOL_BP})"
    )
    for tol in cfg.EXP11_NEAR_BEST_BP:
        print(f"all p within {tol} bp of best: {ind[f'all_p_within_{tol}bp_of_best']:.3f} "
              f"(paper {cfg.PAPER_EXP11_NEAR_BEST[tol]:.3f})")
    for pair, d in res["per_pair"].items():
        print(f"{pair}: n={d['n']}, lowest median RMS at p={d['best_p']}")
    n_p0 = sum(d["best_p"] == 0.0 for d in res["per_pair"].values())
    print(f"pairs with lowest median RMS at p=0: {n_p0} of {len(res['per_pair'])} (paper {cfg.PAPER_EXP11_PAIRS_P0_BEST} of 6)")
    print(f"p=1 shooting vs closed-form SABR distance: max rel. error {res['p1_closed_form_max_rel_error']:.2e}")
    print(f"runtime {res['runtime_s']:.0f} s (data {res['runtime_load_s']:.0f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="paper settings (weekly smiles)")
    ap.add_argument("--quick", action="store_true", help="tiny slice for smoke runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    main(full=args.full, quick=args.quick)
