"""Experiment 9: validation of the geometric SABR smile, the conditioned paths and the heat kernel (paper Sec. 8, Fig. 4).

Run: python -m exp.exp9_sabr_asymptotics [--full] [--quick] [--out-dir DIR]
Default is a reduced Monte Carlo size, --full uses the paper-scale path counts of src/config.py, --quick is a tiny smoke run.
(a) beta = 1 identity, (b) smiles at T = 0.5 against Monte Carlo, (c) mean |implied-vol error| by maturity,
(d) conditioned mean paths against geodesics, (e) McKean vs Varadhan heat kernel, (f) rho = 0 path functional.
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

from src import config as cfg  # noqa: E402
from src.heat_kernel import heat_equation_residual, relative_error, total_mass  # noqa: E402
from src.hyperbolic import geometric_smile, poincare_distance  # noqa: E402
from src.sabr import hagan_implied_vol  # noqa: E402
from src.sabr_mc import conditioned_mean_path, geodesic_path, mc_smile, rho0_functional  # noqa: E402

LOG = logging.getLogger("exp9")
BP = 1e4


def run_sizes(full: bool, quick: bool) -> dict[str, int]:
    """Monte Carlo sizes of the selected run mode."""
    if quick:
        return {"paths": cfg.EXP9_N_PATHS_QUICK, "steps": cfg.EXP9_N_STEPS_QUICK, "c_paths": cfg.EXP9_N_PATHS_QUICK,
                "c_steps": cfg.EXP9_N_STEPS_QUICK, "r_paths": cfg.EXP9_N_PATHS_QUICK}
    if full:
        return {"paths": cfg.EXP9_N_PATHS_PAPER, "steps": cfg.EXP9_N_STEPS_PAPER, "c_paths": cfg.EXP9_FIG4C_N_PATHS_PAPER,
                "c_steps": cfg.EXP9_FIG4C_N_STEPS, "r_paths": cfg.EXP9_RHO0_N_PATHS_PAPER}
    return {"paths": cfg.EXP9_N_PATHS_RUN, "steps": cfg.EXP9_N_STEPS_RUN, "c_paths": cfg.EXP9_FIG4C_N_PATHS_RUN,
            "c_steps": cfg.EXP9_FIG4C_N_STEPS, "r_paths": cfg.EXP9_RHO0_N_PATHS_RUN}


def hagan_beta1(K: np.ndarray, T: float, include_time_correction: bool) -> np.ndarray:
    """Hagan's lognormal-case implied vol (src.sabr) with or without the O(T) bracket."""
    return hagan_implied_vol(K, cfg.EXP9_F, T, cfg.EXP9_ALPHA, cfg.EXP9_BETA, cfg.EXP9_NU, cfg.EXP9_RHO,
                             include_time_correction=include_time_correction)


def geodesic_beta1(K: np.ndarray) -> np.ndarray:
    """Geometric smile |log(F/K)| / d(K) (paper Eq. 13) for the Fig. 4(a,b) parameters."""
    return geometric_smile(cfg.EXP9_F, K, cfg.EXP9_ALPHA, cfg.EXP9_BETA, cfg.EXP9_NU, cfg.EXP9_RHO)


def run_identity() -> dict[str, float]:
    """Max |geometric smile - leading Hagan| over a log-moneyness grid, in bp (paper: 1.2e-11 bp)."""
    logm = np.linspace(*cfg.EXP9_IDENTITY_LOGM_RANGE, cfg.EXP9_N_IDENTITY)
    logm = logm[np.abs(logm) > 1e-6]
    K = cfg.EXP9_F * np.exp(logm)
    diff = np.abs(geodesic_beta1(K) - hagan_beta1(K, 1.0, False)) * BP
    return {"max_diff_bp": float(diff.max()), "paper_bp": cfg.PAPER_EXP9_IDENTITY_BP, "n_strikes": int(K.size)}


def run_fig4a(sz: dict[str, int], out: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    """Smiles at T = 0.5: geodesic, full Hagan and Monte Carlo with its standard error."""
    T = cfg.EXP9_T_FIG4A
    logm = np.linspace(*cfg.EXP9_LOGM_RANGE_FIG4A, cfg.EXP9_N_STRIKES_FIG4A)
    K = cfg.EXP9_F * np.exp(logm)
    mc = mc_smile(cfg.EXP9_F, K, T, cfg.EXP9_ALPHA, cfg.EXP9_NU, cfg.EXP9_RHO, sz["paths"], sz["steps"], cfg.EXP9_SEED)
    df = pd.DataFrame({"log_moneyness": logm, "geodesic": geodesic_beta1(K), "hagan_full": hagan_beta1(K, T, True),
                       "mc": mc.vol, "mc_se": mc.vol_se})
    summary = {
        "mean_abs_geodesic_vs_mc_bp": float(np.mean(np.abs(df.geodesic - df.mc)) * BP),
        "mean_abs_hagan_vs_mc_bp": float(np.mean(np.abs(df.hagan_full - df.mc)) * BP),
        "max_abs_geodesic_vs_mc_bp": float(np.max(np.abs(df.geodesic - df.mc)) * BP),
        "max_abs_hagan_vs_mc_bp": float(np.max(np.abs(df.hagan_full - df.mc)) * BP),
        "max_mc_se_bp": float(df.mc_se.max() * BP), "mean_mc_se_bp": float(df.mc_se.mean() * BP),
    }
    df.to_csv(out / "exp9_fig4a.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(logm, 100 * df.geodesic, label="geodesic")
    ax.plot(logm, 100 * df.hagan_full, "--", label="Hagan (full)")
    ax.fill_between(logm, 100 * (df.mc - df.mc_se), 100 * (df.mc + df.mc_se), color="gray", alpha=0.5, label="MC $\\pm$1 s.e.")
    ax.plot(logm, 100 * df.mc, "k.", ms=3)
    ax.set(xlabel="log(K/F)", ylabel="implied vol (%)", title=f"beta=1, T={T}: smile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "exp9_fig4a.png", dpi=130)
    plt.close(fig)
    return df, summary


def loglog_slope(T: np.ndarray, err: np.ndarray) -> float:
    """Least-squares slope of log(err) against log(T)."""
    return float(np.polyfit(np.log(T), np.log(err), 1)[0])


def window_errors(T: float, logm: np.ndarray, seed: int, sz: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """|geodesic - MC| and |Hagan - MC| implied-vol errors and MC standard errors (bp) on a log-moneyness grid."""
    K = cfg.EXP9_F * np.exp(logm)
    mc = mc_smile(cfg.EXP9_F, K, T, cfg.EXP9_ALPHA, cfg.EXP9_NU, cfg.EXP9_RHO, sz["paths"], sz["steps"], seed)
    return (np.abs(geodesic_beta1(K) - mc.vol) * BP, np.abs(hagan_beta1(K, T, True) - mc.vol) * BP, mc.vol_se * BP)


def run_fig4b(sz: dict[str, int], out: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Mean |implied-vol error| against Monte Carlo by maturity.

    Strike windows (the paper does not state them): 'capped' |log(K/F)| <= min(c, cap alpha sqrt(T)) (main, c = EXP9_LOGM_WINDOW),
    fixed 'logm' |log(K/F)| <= c, and 'sd' |log(K/F)| <= c alpha sqrt(T).
    """
    rows = []
    for i, T in enumerate(cfg.EXP9_MATURITIES):
        scale = cfg.EXP9_ALPHA * np.sqrt(T)
        families = {"capped": (cfg.EXP9_LOGM_WINDOW_SCAN, lambda c: min(c, cfg.EXP9_STRIKE_CAP_SD * scale)),
                    "logm": (cfg.EXP9_LOGM_WINDOW_SCAN, lambda c: c),
                    "sd": (cfg.EXP9_STRIKE_SD_SCAN, lambda c: c * scale)}
        for j, (family, (widths, half_width)) in enumerate(families.items()):
            h = half_width(max(widths))
            y = np.linspace(-h, h, cfg.EXP9_N_STRIKES_FIG4B)
            e_geo, e_hag, se = window_errors(T, y, cfg.EXP9_SEED + 1 + 3 * i + j, sz)
            for c in widths:
                m = np.abs(y) <= half_width(c) + 1e-12
                rows.append({"maturity": T, "window": family, "half_width": c, "n_strikes": int(m.sum()),
                             "n_valid": int(np.isfinite(e_geo[m]).sum()), "geodesic_bp": np.nanmean(e_geo[m]),
                             "hagan_bp": np.nanmean(e_hag[m]), "mc_se_bp": np.nanmean(se[m]), "mc_se_max_bp": np.nanmax(se[m])})
    df = pd.DataFrame(rows)
    df.to_csv(out / "exp9_fig4b.csv", index=False)
    main_rows = df[(df.window == "capped") & (df.half_width == cfg.EXP9_LOGM_WINDOW)]
    slopes = {f"{w}:{c}": {"geodesic": loglog_slope(g.maturity.values, g.geodesic_bp.values),
                           "hagan": loglog_slope(g.maturity.values, g.hagan_bp.values)} for (w, c), g in df.groupby(["window", "half_width"])}
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(main_rows.maturity, main_rows.geodesic_bp, "o-", label="geodesic")
    ax.loglog(main_rows.maturity, main_rows.hagan_bp, "s--", label="Hagan (full)")
    ax.loglog(main_rows.maturity, main_rows.mc_se_bp, "k:", label="MC s.e.")
    ax.set(xlabel="maturity T (years)", ylabel="mean |IV error| vs MC (bp)", title=f"strikes |log(K/F)| <= min({cfg.EXP9_LOGM_WINDOW}, {cfg.EXP9_STRIKE_CAP_SD:g} alpha sqrt(T))")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "exp9_fig4b.png", dpi=130)
    plt.close(fig)
    return df, {"slopes": slopes}


def path_deviation(cp, endpoint_eta: float, T: float) -> dict[str, float]:
    """Deviation of the conditional mean path from the geodesic joining (xi0, eta0) to the endpoint with eta_T = endpoint_eta.

    The geodesic is traversed at constant hyperbolic speed, aligned with calendar time (u = t/T). 'rms' is the RMS over the
    time grid of the SABR-metric distance (Eq. 5, d_unit / nu) between the mean path and the geodesic point; 'pct_length'
    is rms / d in percent, d the geodesic length. 'rms_xi_eta' is the Euclidean RMS in the (xi, eta) chart.
    """
    a, nu, rho = cfg.EXP9_FIG4C_ALPHA, cfg.EXP9_FIG4C_NU, cfg.EXP9_FIG4C_RHO
    s = np.sqrt(1.0 - rho**2)
    p0 = (-rho * a / nu / s, a / nu)
    p1 = ((cfg.EXP9_FIG4C_LOGM - rho * endpoint_eta) / s, endpoint_eta)
    gx, gy = geodesic_path(p0, p1, cp.t / T)
    dev2 = (gx - cp.xi) ** 2 + (gy - cp.eta) ** 2
    rms = float(np.sqrt(np.mean(poincare_distance(gx, gy, cp.xi, cp.eta, nu) ** 2)))
    length = float(poincare_distance(*p0, *p1, nu))
    return {"rms": rms, "length": length, "pct_length": 100.0 * rms / length,
            "rms_xi_eta": float(np.sqrt(dev2.mean())), "max_dev_xi_eta": float(np.sqrt(dev2.max()))}


def run_fig4c(sz: dict[str, int], out: Path) -> pd.DataFrame:
    """Conditional mean path given log(F_T/F_0) = 0.5 against the geodesic to the optimal terminal vol (and, as a diagnostic, to the mean terminal vol)."""
    a, nu, rho = cfg.EXP9_FIG4C_ALPHA, cfg.EXP9_FIG4C_NU, cfg.EXP9_FIG4C_RHO
    z = nu / a * (-cfg.EXP9_FIG4C_LOGM)
    eta_star = a * np.sqrt(1.0 - 2.0 * rho * z + z * z) / nu
    rows, curves = [], []
    for i, T in enumerate(cfg.EXP9_FIG4C_MATURITIES):
        cp = conditioned_mean_path(T, a, nu, rho, cfg.EXP9_FIG4C_LOGM, sz["c_paths"], sz["c_steps"], cfg.EXP9_SEED + 100 + i)
        curves.append(cp)
        for name, eta_T in (("sigma_star", float(eta_star)), ("conditional_mean", float(cp.eta[-1]))):
            dev = path_deviation(cp, eta_T, T)
            rows.append({"maturity": T, "endpoint": name, "eta_T": eta_T, "ess": cp.ess, "n_paths": cp.n_paths, **dev,
                         "paper_rms": cfg.PAPER_EXP9_FIG4C_RMS[i] if i < len(cfg.PAPER_EXP9_FIG4C_RMS) else np.nan,
                         "paper_pct": cfg.PAPER_EXP9_FIG4C_PCT[i] if i < len(cfg.PAPER_EXP9_FIG4C_PCT) else np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(out / "exp9_fig4c.csv", index=False)
    fig, axes = plt.subplots(1, len(curves), figsize=(4 * len(curves), 3.6))
    s = np.sqrt(1.0 - rho**2)
    for ax, T, cp in zip(np.atleast_1d(axes), cfg.EXP9_FIG4C_MATURITIES, curves):
        p1 = ((cfg.EXP9_FIG4C_LOGM - rho * eta_star) / s, eta_star)
        gx, gy = geodesic_path((-rho * a / nu / s, a / nu), p1, np.linspace(0, 1, 200))
        ax.plot(gx, gy, "k-", label="geodesic")
        ax.plot(cp.xi, cp.eta, "r--", label="conditional mean")
        ax.set(xlabel=r"$\xi$", ylabel=r"$\eta$", title=f"T={T:.3g}")
    np.atleast_1d(axes)[0].legend()
    fig.tight_layout()
    fig.savefig(out / "exp9_fig4c.png", dpi=130)
    plt.close(fig)
    return df


def run_fig4d(out: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    """Relative error of the Varadhan form (with / without volume factor) against the McKean kernel."""
    rows = []
    for tau in cfg.EXP9_HEAT_TIMES:
        for d in cfg.EXP9_HEAT_DISTANCES:
            rows.append({"tau": tau, "d": d, "err_with_factor": relative_error(d, tau, True),
                         "err_without_factor": relative_error(d, tau, False)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "exp9_fig4d.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for d, g in df.groupby("d"):
        axes[0].loglog(g.tau, g.err_with_factor, "o-", label=f"d={d:g}")
        axes[1].loglog(g.tau, g.err_without_factor, "o-", label=f"d={d:g}")
    axes[0].set(xlabel="heat time", ylabel="relative error", title="Varadhan with sqrt(d/sinh d)")
    axes[1].set(xlabel="heat time", title="Varadhan without volume factor")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "exp9_fig4d.png", dpi=130)
    plt.close(fig)
    near = df[df.d <= 2.0]
    d2 = df[(df.d == 2.0) & (df.tau >= 1e-2)]
    summary = {
        "with_factor_min": float(near.err_with_factor.min()), "with_factor_max": float(near.err_with_factor.max()),
        "slope_loglog_d0": loglog_slope(df[df.d == 0.0].tau.values, df[df.d == 0.0].err_with_factor.values),
        "coeff_error_over_tau_d0": float((df[df.d == 0.0].err_with_factor / df[df.d == 0.0].tau).iloc[0]),
        "without_factor_d2_min": float(d2.err_without_factor.min()), "without_factor_d2_max": float(d2.err_without_factor.max()),
        "without_factor_d5_min": float(df[df.d == 5.0].err_without_factor.min()),
        "without_factor_d5_max": float(df[df.d == 5.0].err_without_factor.max()),
        "total_mass_tau_0.01": total_mass(0.01), "total_mass_tau_0.5": total_mass(0.5),
        "heat_equation_residual_max": max(heat_equation_residual(d, t) for d, t in ((0.5, 0.1), (1.0, 0.3), (2.0, 0.05))),
    }
    return df, summary


def run_rho0(sz: dict[str, int], out: Path) -> pd.DataFrame:
    """E[exp(-V/8) | endpoints] at rho = 0 from the bridge simulation and its cumulant (Jensen gap) estimate."""
    rows = []
    for i, (T, x, sig) in enumerate(cfg.EXP9_RHO0_CASES):
        r = rho0_functional(T, cfg.EXP9_ALPHA, cfg.EXP9_NU, x, sig, sz["r_paths"], sz["steps"], cfg.EXP9_SEED + 200 + i)
        rows.append({"T": T, "x_move": x, "sigma_T": sig, "functional": r.functional, "functional_se": r.functional_se,
                     "jensen_cumulant": r.jensen_cumulant, "mean_v": r.mean_v, "var_v": r.var_v,
                     "exp_minus_mean_v_over_8": float(np.exp(-r.mean_v / 8.0)),
                     "rel_diff_functional_vs_cumulant": abs(r.functional / r.jensen_cumulant - 1.0),
                     "density_ratio_vs_mckean": r.density_ratio, "ess": r.ess})
    df = pd.DataFrame(rows)
    df.to_csv(out / "exp9_rho0.csv", index=False)
    return df


def print_report(res: dict, sz: dict[str, int], elapsed: dict[str, float]) -> None:
    """Print measured numbers next to the paper's."""
    pr = print
    pr(f"\n== exp 9 | MC paths {sz['paths']}, steps {sz['steps']} | seconds {json.dumps({k: round(v, 1) for k, v in elapsed.items()})}")
    pr(f"(1) identity max diff {res['identity']['max_diff_bp']:.2e} bp   (paper {cfg.PAPER_EXP9_IDENTITY_BP:.1e} bp)")
    a = res["fig4a"]
    pr("(2) Fig 4a, T=0.5 [geodesic, Hagan, MC] % (measured | paper):")
    for lm, paper in cfg.PAPER_EXP9_FIG4A.items():
        i = int(np.argmin(np.abs(a.log_moneyness - lm)))
        pr(f"    logm {a.log_moneyness[i]:+.2f}: {100 * a.geodesic[i]:.2f} {100 * a.hagan_full[i]:.2f} {100 * a.mc[i]:.2f} (+-{BP * a.mc_se[i]:.1f}bp)  | {paper}")
    pr(f"    mean |geo-MC| {res['fig4a_summary']['mean_abs_geodesic_vs_mc_bp']:.1f} bp, mean |Hagan-MC| "
       f"{res['fig4a_summary']['mean_abs_hagan_vs_mc_bp']:.1f} bp (paper {cfg.PAPER_EXP9_FIG4A_GAP_BP}); mean MC s.e. {res['fig4a_summary']['mean_mc_se_bp']:.2f} bp")
    pr(f"    max |geo-MC| {res['fig4a_summary']['max_abs_geodesic_vs_mc_bp']:.1f} bp, max |Hagan-MC| {res['fig4a_summary']['max_abs_hagan_vs_mc_bp']:.1f} bp")
    b = res["fig4b"]
    pr(f"(3) Fig 4b strike window |log(K/F)| <= min({cfg.EXP9_LOGM_WINDOW}, {cfg.EXP9_STRIKE_CAP_SD:g} alpha sqrt(T)) (measured geodesic / Hagan / MC s.e. in bp):")
    m = b[(b.window == "capped") & (b.half_width == cfg.EXP9_LOGM_WINDOW)]
    for (_, r), pg, ph in zip(m.iterrows(), cfg.PAPER_EXP9_FIG4B_GEODESIC_BP, cfg.PAPER_EXP9_FIG4B_HAGAN_BP):
        pr(f"    T={r.maturity:.4f}: {r.geodesic_bp:6.1f} / {r.hagan_bp:6.1f} / {r.mc_se_bp:4.2f}   paper {pg} / {ph}")
    sl = res["fig4b_summary"]["slopes"]
    pr(f"    log-log slope vs T (geodesic, Hagan) main window: {sl[f'capped:{cfg.EXP9_LOGM_WINDOW}']}; paper MC-error slope {cfg.PAPER_EXP9_SLOPE_RANGE}")
    pr("    other windows: see results/exp9_fig4b.csv")
    c = res["fig4c"]
    pr("(4) Fig 4c RMS (SABR-metric distance) / % of geodesic length (measured | paper):")
    for _, r in c.iterrows():
        pr(f"    T={r.maturity:.4f} {r.endpoint:16s} rms {r.rms:.4f} (xi,eta: {r.rms_xi_eta:.4f}) {r.pct_length:5.2f}%  ESS {r.ess:.0f} | {r.paper_rms} / {r.paper_pct}%")
    pr(f"(5) heat kernel {json.dumps({k: float(f'{v:.4g}') for k, v in res['fig4d_summary'].items()})}")
    pr(f"    paper: with factor {cfg.PAPER_EXP9_HEAT_ERR_RANGE}, without at d=2 {cfg.PAPER_EXP9_NOFACTOR_D2_RANGE}")
    pr("(6) rho=0 functional:")
    pr(res["rho0"].to_string(index=False, float_format=lambda v: f"{v:.6g}"))


def main(argv: list[str] | None = None) -> dict:
    """Run all parts; write aggregate results to results/ (or --out-dir) and print the paper comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="paper-scale Monte Carlo sizes")
    parser.add_argument("--quick", action="store_true", help="tiny sizes for smoke tests")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sz = run_sizes(args.full, args.quick)
    LOG.info("configuration: full=%s quick=%s sizes=%s", args.full, args.quick, sz)
    res, elapsed = {}, {}
    steps = [("identity", lambda: run_identity()), ("fig4a", lambda: run_fig4a(sz, out)), ("fig4b", lambda: run_fig4b(sz, out)),
             ("fig4c", lambda: run_fig4c(sz, out)), ("fig4d", lambda: run_fig4d(out)), ("rho0", lambda: run_rho0(sz, out))]
    for name, fn in steps:
        t0 = time.perf_counter()
        r = fn()
        elapsed[name] = time.perf_counter() - t0
        if isinstance(r, tuple):
            res[name], res[name + "_summary"] = r
        else:
            res[name] = r
    summary = {"identity": res["identity"], "fig4a": res["fig4a_summary"], "fig4b": res["fig4b_summary"],
               "fig4c": res["fig4c"].drop(columns=["paper_rms", "paper_pct"]).to_dict("records"), "fig4d": res["fig4d_summary"], "elapsed_s": elapsed, "sizes": sz}
    (out / "exp9_summary.json").write_text(json.dumps(summary, indent=2))
    print_report(res, sz, elapsed)
    return res


if __name__ == "__main__":
    main()
