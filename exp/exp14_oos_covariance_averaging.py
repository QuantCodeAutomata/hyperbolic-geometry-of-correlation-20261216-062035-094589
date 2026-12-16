"""Experiment 14: out-of-sample covariance averaging on 10 ETFs (paper Sec. 5, Table 10, Fig. 5).

Usage: python -m exp.exp14_oos_covariance_averaging [--full]
The default run uses fewer bootstrap resamples and Gaussian-control replications; --full uses the
paper values and adds the 8-fund robustness set. Only aggregate statistics are written.
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_ohlcv
from src import config, cov_averaging as ca

RESULTS = Path("results")
LOG = logging.getLogger("exp14")
KEY_SCHEMES = ("euclid", "karcher")


def config_label(w: int, n: int, h: int) -> str:
    """Label '<w>x<n>' of a configuration (h is implied by Table 10)."""
    return f"{w}x{n}"


def log_ratios(result: dict[str, np.ndarray]) -> np.ndarray:
    """(R, 6) log(realised/reported) per rebalancing date and scheme."""
    return np.log(result["realised"] / result["reported"])


def table_row(result: dict[str, np.ndarray]) -> dict[str, float]:
    """Under-report (%) of every scheme plus the Ledoit-Wolf excess realised vol over Euclid (%)."""
    row = dict(zip(ca.SCHEMES, 100.0 * ca.underreport(log_ratios(result))))
    realised = np.log(result["realised"])
    j_lw, j_eu = ca.SCHEMES.index("ledoit_wolf"), ca.SCHEMES.index("euclid")
    row["lw_extra_realised_vol_pct"] = 100.0 * (np.exp(np.mean(realised[:, j_lw] - realised[:, j_eu])) - 1.0)
    row["n_dates"] = len(result["positions"])
    return row


def bootstrap_rows(result: dict[str, np.ndarray], n_boot: int, rng: np.random.Generator) -> dict[str, tuple]:
    """(lower, point, upper) in % of the Euclid and Karcher under-report, moving-block bootstrap."""
    lr = log_ratios(result)
    out = {}
    for name in KEY_SCHEMES:
        lo, pt, hi = ca.block_bootstrap_interval(lr[:, ca.SCHEMES.index(name)], config.EXP14_BOOTSTRAP_BLOCK, n_boot, rng)
        out[name] = (100 * lo, 100 * pt, 100 * hi)
    return out


def control_rows(returns: pd.DataFrame, configs: list, reps: int, seed: int) -> dict[str, dict[str, float]]:
    """Under-report (%) of all schemes under Gaussian returns with constant (full-sample) covariance,
    averaged over `reps` seeded replications."""
    rng = np.random.default_rng(seed)
    values = returns.to_numpy()
    acc = {config_label(*c): [] for c in configs}
    for _ in range(reps):
        sim = ca.gaussian_control_returns(values, rng)
        for c in configs:
            res = ca.run_protocol(sim, returns.index, *c[:2], c[2])
            acc[config_label(*c)].append(100.0 * ca.underreport(log_ratios(res)))
    return {k: dict(zip(ca.SCHEMES, np.mean(v, axis=0))) for k, v in acc.items()}


def analyse(returns: pd.DataFrame, configs: list, n_boot: int, reps: int, seed: int) -> dict:
    """Table 10, bootstrap intervals and Gaussian control for the given daily log returns."""
    rng = np.random.default_rng(seed)
    values = returns.to_numpy()
    table, boot = {}, {}
    for w, n, h in configs:
        label = config_label(w, n, h)
        result = ca.run_protocol(values, returns.index, w, n, h)
        table[label] = table_row(result)
        boot[label] = bootstrap_rows(result, n_boot, rng)
        LOG.info("%s: %s", label, {k: round(v, 1) for k, v in table[label].items()})
    control = control_rows(returns, configs, reps, seed + 1) if reps > 0 else {}
    return {"table10": table, "bootstrap": boot, "control": control}


def decomposition(out: dict, scheme: str = "karcher") -> dict[str, dict[str, float]]:
    """Observed under-report split into constant-covariance noise (control) and regime part (rest)."""
    return {
        k: {"observed": out["table10"][k][scheme], "noise": out["control"][k][scheme],
            "regime": out["table10"][k][scheme] - out["control"][k][scheme]}
        for k in out["control"]
    }


def wishart_check(rng: np.random.Generator) -> dict[str, float]:
    """Simulated vs analytic Wishart log-shift b at the configured (dof, p)."""
    dof, p = config.EXP14_WISHART_CHECK
    return {"simulated": ca.wishart_shift_simulated(dof, p, config.EXP14_WISHART_SIMS, rng),
            "analytic": ca.spd.wishart_log_shift(dof, p)}


def plot_fig5(out: dict, path_a: Path, path_b: Path) -> None:
    """Fig. 5(a): Euclid and Karcher under-report with bootstrap intervals; 5(b): noise + regime split."""
    labels = list(out["table10"])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4))
    for off, name, color in ((-0.1, "euclid", "tab:blue"), (0.1, "karcher", "tab:red")):
        lo, pt, hi = np.array([out["bootstrap"][k][name] for k in labels]).T
        ax.errorbar(x + off, pt, yerr=[pt - lo, hi - pt], fmt="o", color=color, capsize=4, label=name)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x, labels)
    ax.set_xlabel("window length x number of windows")
    ax.set_ylabel("under-report (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path_a, dpi=150)
    plt.close(fig)
    dec = decomposition(out)
    keys = list(dec)
    fig, ax = plt.subplots(figsize=(7, 4))
    noise = [dec[k]["noise"] for k in keys]
    regime = [dec[k]["regime"] for k in keys]
    ax.bar(keys, noise, label="estimation noise (Gaussian control)", color="tab:gray")
    ax.bar(keys, regime, bottom=noise, label="regime dynamics (observed - control)", color="tab:red")
    ax.set_ylabel("Karcher under-report (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path_b, dpi=150)
    plt.close(fig)


def load_returns(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Daily log returns from the shared data loader (dividend-adjusted closes)."""
    bars, _ = load_ohlcv(tickers, start, end)
    return ca.returns_from_ohlcv(bars)[tickers]


def print_report(name: str, out: dict) -> None:
    """Log the measured Table 10 / bootstrap / control next to the paper's numbers."""
    p = config
    LOG.info("== %s: under-report %% (euclid, bures, logeuclid, karcher, karcher_corr, ledoit_wolf | LW extra vol | n)", name)
    for k, row in out["table10"].items():
        LOG.info("%-6s %s | %.1f | %d", k, " ".join(f"{row[s]:7.1f}" for s in ca.SCHEMES), row["lw_extra_realised_vol_pct"], row["n_dates"])
    LOG.info("paper 21x12 %s", p.PAPER_EXP14_TABLE10_ROW_21x12)
    LOG.info("paper ranges %s; LW extra vol %s", p.PAPER_EXP14_RANGES, p.PAPER_EXP14_LW_EXTRA_VOL_PCT)
    for k, b in out["bootstrap"].items():
        LOG.info("%-6s karcher CI %s (paper %s) | euclid CI %s", k, np.round(b["karcher"], 1), p.PAPER_EXP14_KARCHER_CI.get(k), np.round(b["euclid"], 1))
    for k, d in decomposition(out).items():
        LOG.info("%-6s control karcher %.1f (paper %s) observed-control %.1f (paper %s)", k, d["noise"],
                 p.PAPER_EXP14_CONTROL_KARCHER.get(k), d["regime"], p.PAPER_EXP14_OBSERVED_MINUS_CONTROL.get(k))


def main(full: bool = False) -> dict:
    """Run experiment 14 and write results/exp14_*."""
    n_boot = config.EXP14_N_BOOT_PAPER if full else config.EXP14_N_BOOT_RUN
    reps = config.EXP14_CONTROL_REPS_PAPER if full else config.EXP14_CONTROL_REPS_RUN
    LOG.info("full=%s n_boot=%d control_reps=%d configs=%s seed=%d", full, n_boot, reps, config.EXP14_CONFIGS, config.EXP14_SEED)
    returns = load_returns(config.EXP14_TICKERS, config.EXP14_START, config.EXP14_END)
    LOG.info("returns: %d rows (paper 4907), %d assets", *returns.shape)
    out = analyse(returns, config.EXP14_CONFIGS, n_boot, reps, config.EXP14_SEED)
    out["wishart_shift"] = wishart_check(np.random.default_rng(config.EXP14_SEED))
    out["wishart_shift_paper"] = config.PAPER_EXP14_WISHART_B
    LOG.info("Wishart shift %s (paper %s)", out["wishart_shift"], config.PAPER_EXP14_WISHART_B)
    print_report("10 ETFs", out)
    if full:
        robust = load_returns(config.EXP14_ROBUST_TICKERS, config.EXP14_ROBUST_START, config.EXP14_END)
        out["robustness_8_funds"] = analyse(robust, config.EXP14_CONFIGS, n_boot, 0, config.EXP14_SEED)
        print_report("8 funds, start " + config.EXP14_ROBUST_START, out["robustness_8_funds"])
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(out["table10"]).T.to_csv(RESULTS / "exp14_table10.csv", index_label="config")
    pd.DataFrame({k: {f"{s}_{q}": v for s, t in b.items() for q, v in zip(("lo", "point", "hi"), t)}
                  for k, b in out["bootstrap"].items()}).T.to_csv(RESULTS / "exp14_bootstrap.csv", index_label="config")
    if out["control"]:
        pd.DataFrame(out["control"]).T.to_csv(RESULTS / "exp14_control.csv", index_label="config")
        plot_fig5(out, RESULTS / "exp14_fig5a.png", RESULTS / "exp14_fig5b.png")
    (RESULTS / "exp14_summary.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="paper-size bootstrap/control and the 8-fund robustness set")
    main(parser.parse_args().full)
