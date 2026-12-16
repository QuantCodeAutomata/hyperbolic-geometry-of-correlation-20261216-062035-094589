"""Experiment 8: curvature taxonomy of the p-family, Heston curvature and geodesics, geometric Heston smile (paper Sec. 7, Table 6).

Usage: python -m exp.exp8_curvature_taxonomy [--full] [--quick]
The default run uses 200k Monte Carlo paths; --full uses the paper-scale settings from src/config.py.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp

from src import config, curvature, geodesics, heston, hyperbolic

RESULTS = Path("results")
LOG = logging.getLogger("exp8")


def symbolic_curvature() -> dict:
    """Symbolic derivation of eq. (22), Proposition 8 and the Heston curvature (rho and beta cancel)."""
    k_x = curvature.p_family_curvature_symbolic()
    target = curvature.NU**2 * (curvature.P - 2) * curvature.SIGMA ** (2 * (curvature.P - 1))
    k_beta = curvature.p_family_curvature_symbolic(sp.Rational(1, 2))
    k_beta_sym = curvature.p_family_curvature_symbolic(sp.Symbol("beta", positive=True))
    heston_k = {chart: curvature.heston_curvature_symbolic(chart) for chart in ("xv", "Sv")}
    heston_target = -curvature.XI**2 / (2 * curvature.V)
    nu_eff = curvature.XI / 2
    return {
        "K_p_family_x_chart": str(k_x), "eq22_matches": sp.simplify(k_x - target) == 0,
        "beta_half_matches": sp.simplify(k_beta - target) == 0, "beta_symbolic_matches": sp.simplify(k_beta_sym - target) == 0,
        "constant_curvature_p": [str(p) for p in curvature.constant_curvature_exponents()],
        "K_at_p1": str(sp.simplify(target.subs(curvature.P, 1))), "K_at_p2": str(sp.simplify(target.subs(curvature.P, 2))),
        "heston_K": {c: str(k) for c, k in heston_k.items()},
        "heston_matches": {c: sp.simplify(k - heston_target) == 0 for c, k in heston_k.items()},
        "heston_rho_free": all(not k.has(curvature.RHO) for k in heston_k.values()),
        "heston_equals_p0_family": sp.simplify(target.subs({curvature.P: 0, curvature.NU: nu_eff, curvature.SIGMA: sp.sqrt(curvature.V)}) - heston_target) == 0,
    }


def finite_difference_check() -> dict:
    """Max |K_FD - K_eq22| / (nu^2 sigma^{2(p-1)}) over the grid of config.EXP8_FD_*; eighth-order stencils in long double."""
    worst, n = 0.0, 0
    for nu in config.EXP8_FD_NU:
        for rho in config.EXP8_FD_RHO:
            for p in config.EXP8_FD_P:
                metric = curvature.p_family_metric_numeric(nu, rho, p)
                for s in config.EXP8_FD_SIGMA:
                    h = config.EXP8_FD_REL_STEP * s
                    k_fd = curvature.gauss_curvature_fd(metric, np.array([0.0, s]), (h, h), 8)
                    scale = nu**2 * s ** (2 * (p - 1))
                    worst = max(worst, abs(k_fd - curvature.p_family_curvature(s, nu, p)) / scale)
                    n += 1
    return {"max_scaled_error": worst, "n_points": n, "rel_step": config.EXP8_FD_REL_STEP, "stencil_order": 8}


def figure_2d(out_dir: Path) -> Path:
    """Fig. 2(d): K(sigma) of the p-family for nu = EXP8_NU_FIG, clipped below at EXP8_K_CLIP_FIG."""
    s = np.linspace(*config.EXP8_SIGMA_RANGE_FIG, 400)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for p in config.EXP8_P_FIG:
        k = np.maximum(curvature.p_family_curvature(s, config.EXP8_NU_FIG, p), config.EXP8_K_CLIP_FIG)
        ax.plot(s, k, label=f"p = {p:g}")
    ax.set_xlabel(r"$\sigma$")
    ax.set_ylabel("Gauss curvature K")
    ax.set_title(rf"K(σ; p, ν) = ν²(p−2)σ^(2(p−1)), ν = {config.EXP8_NU_FIG}")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "exp8_fig2d.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_3a(out_dir: Path) -> tuple[Path, float]:
    """Fig. 3(a): Heston curvature K = -xi^2/(2v), xi = EXP8_XI_FIG3; returns the path and K(v0)."""
    xi = config.EXP8_XI_FIG3
    v = np.linspace(*config.EXP8_V_RANGE_FIG3, 400)
    v0 = config.EXP8_HESTON["v0"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(v, curvature.heston_curvature(v, xi))
    ax.plot([v0], [curvature.heston_curvature(v0, xi)], "ro", label=f"v0 = {v0}: K = {curvature.heston_curvature(v0, xi):.3f}")
    ax.set_xlabel("v")
    ax.set_ylabel("Gauss curvature K")
    ax.set_title(rf"Heston: K = −ξ²/(2v), ξ = {xi}")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "exp8_fig3a.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path, float(curvature.heston_curvature(v0, xi))


def cir_curvature_ranges() -> dict:
    """Exact CIR quantile range of v and the induced curvature range for each horizon in EXP8_HORIZONS_CIR.

    Curvature spread over the horizon: (K(v_hi) - K(v_lo)) / |K(v0)| - the width of the 1-99 % curvature band relative to the
    curvature at the initial variance; 'spread_factor' is v_hi / v_lo. 'iqr_half_range_over_v0' is (v_75 - v_25) / (2 v0).
    """
    p = config.EXP8_HESTON
    out = {}
    q_lo, q_hi = config.EXP8_CIR_QUANTILES
    for name, T in config.EXP8_HORIZONS_CIR.items():
        v_lo, v_hi, v25, v75 = heston.cir_variance_quantiles(p["v0"], p["kappa"], p["theta"], p["xi"], T, [q_lo, q_hi, 0.25, 0.75])
        k_lo, k_hi, k0 = (float(curvature.heston_curvature(v, p["xi"])) for v in (v_lo, v_hi, p["v0"]))
        out[name] = {"T": T, "v_lo": float(v_lo), "v_hi": float(v_hi), "K_at_v_lo": k_lo, "K_at_v_hi": k_hi, "K_at_v0": k0,
                     "spread_factor": float(v_hi / v_lo), "curvature_band_over_abs_K0": (k_hi - k_lo) / abs(k0),
                     "iqr_half_range_over_v0": float((v75 - v25) / (2 * p["v0"])),
                     "curvature_iqr_half_range_over_abs_K0": float(abs(curvature.heston_curvature(v25, p["xi"]) - curvature.heston_curvature(v75, p["xi"])) / (2 * abs(k0)))}
    out["feller_ratio"] = 2 * p["kappa"] * p["theta"] / p["xi"] ** 2
    return out


def p1_closed_form_check() -> dict:
    """Reduced shooting solver at p = 1 against the closed-form SABR distance src.hyperbolic.sabr_distance."""
    worst = 0.0
    for rho in (-0.7, -0.3, 0.4):
        for k in (-0.5, -0.1, 0.02, 0.3, 1.0):
            d = geodesics.distance_to_strike_line_p_family(0.3, k, 0.7, rho, 1.0)
            ref = hyperbolic.sabr_distance(1.0, 0.3, float(np.exp(k)), 1.0, 0.7, rho)
            worst = max(worst, abs(d / ref - 1.0))
    return {"max_rel_error": worst}


def solver_accuracy() -> dict:
    """Unit speed, refinement stability and agreement of the general shooting solver with the reduced solver (Heston metric)."""
    h = config.EXP8_HESTON
    metric = geodesics.heston_metric(config.EXP8_UNIT_SPEED_RHO, h["xi"])
    q0 = np.array([0.0, h["v0"]])
    unit = [geodesics.unit_speed_error(metric, geodesics.shoot_geodesic(
        metric, q0, geodesics.unit_initial_velocity(metric, q0, psi), 1.0, t_eval=np.linspace(0.0, 1.0, 301))) for psi in (-1.0, 0.4, 1.3)]
    ks = (-0.2, 0.05, 0.4)
    levels = [[geodesics.geodesic_distance_general(metric, q0, k, rtol=r, atol=a) for k in ks] for r, a in config.EXP8_REFINEMENT_TOLS]
    refine = max(float(np.max(np.abs(np.array(b) / np.array(a) - 1.0))) for a, b in zip(levels[:-1], levels[1:]))
    reduced = np.array([geodesics.distance_to_strike_line_p_family(np.sqrt(h["v0"]), k, h["xi"] / 2, config.EXP8_UNIT_SPEED_RHO, 0.0) for k in ks])
    return {"unit_speed_max_error": float(max(unit)), "refinement_max_rel_change": refine,
            "general_vs_reduced_max_rel": float(np.max(np.abs(np.array(levels[-1]) / reduced - 1.0)))}


def discretised_vs_shooting(n_steps: int, rhos: tuple[float, ...]) -> pd.DataFrame:
    """Relative error of the x-monotone discretised-length minimiser against the exact (shooting) distance, per rho and strike."""
    h = config.EXP8_HESTON
    q0 = np.array([0.0, h["v0"]])
    rows = []
    for rho in rhos:
        metric = geodesics.heston_metric(rho, h["xi"])
        for region, ks in (("deep_otm", config.EXP8_K_GEODESIC), ("near_atm", config.EXP8_K_NEAR_ATM)):
            for k in ks:
                d = float(geodesics.distance_to_strike_line_p_family(np.sqrt(h["v0"]), k, h["xi"] / 2, rho, 0.0))
                dd = geodesics.discretised_length_distance(metric, q0, k, n_steps)
                rows.append({"rho": rho, "region": region, "log_moneyness": k, "d_shooting": d, "d_discretised": dd, "rel_error": dd / d - 1.0})
    return pd.DataFrame(rows)


def summarise_discretised(df: pd.DataFrame) -> dict:
    """Max |rel. error| deep OTM per rho and near the money at rho = EXP8_RHO_NEAR_ATM."""
    deep = df[df.region == "deep_otm"].groupby("rho").rel_error.apply(lambda e: float(e.abs().max()))
    near = df[(df.region == "near_atm") & (df.rho == config.EXP8_RHO_NEAR_ATM)].rel_error.abs().max()
    return {"deep_otm_max_rel_error_by_rho": {str(k): v for k, v in deep.items()}, "near_atm_max_rel_error": float(near),
            "deep_otm_max_rel_error": float(deep.max())}


def cos_validation(n_paths: int) -> dict:
    """COS prices against Gil-Pelaez quadrature (significant digits) and Monte Carlo (z-scores) for the EXP8_HESTON parameters."""
    h = config.EXP8_HESTON
    params = heston.HestonParams(h["v0"], h["kappa"], h["theta"], h["xi"], config.EXP8_TABLE6_RHO)
    K = np.array(config.EXP8_COS_K)
    F = config.EXP8_F
    digits, z_max, abs_err = [], 0.0, 0.0
    for T in config.EXP8_COS_T:
        cf = heston.forward_cf(T, params)
        cos = heston.cos_call_prices(F, K, T, cf)
        gp = heston.gil_pelaez_call(F, K, T, cf)
        liquid = gp >= config.EXP8_COS_MIN_PRICE
        digits.append(float(-np.log10(np.max(np.abs(cos - gp)[liquid] / gp[liquid]))))
        abs_err = max(abs_err, float(np.max(np.abs(cos - gp))))
        mc, se = heston.heston_mc_call(F, K, T, params, n_paths, config.EXP8_MC_STEPS, config.EXP8_MC_SEED)
        z_max = max(z_max, float(np.max(np.abs(mc - cos) / se)))
    return {"min_significant_digits_vs_gil_pelaez": min(digits), "digits_by_maturity": digits, "max_abs_price_error": abs_err, "mc_paths": n_paths, "mc_max_abs_z": z_max}


def table6_rows(rho: float, strikes: np.ndarray) -> pd.DataFrame:
    """Geometric (geodesic distance on the Heston metric) vs exact (COS / Carr-Madan) implied vols; error in basis points."""
    h = config.EXP8_HESTON
    params = heston.HestonParams(h["v0"], h["kappa"], h["theta"], h["xi"], rho)
    F = config.EXP8_F
    k = np.log(strikes / F)
    rows = []
    for name, T in config.EXP8_TABLE6_T.items():
        exact = heston.heston_implied_vols(F, strikes, T, params)
        geo = geodesics.geometric_smile_p_family(np.sqrt(h["v0"]), k, h["xi"] / 2, rho, 0.0)
        for K_, kk, g, e in zip(strikes, k, geo, exact):
            rows.append({"rho": rho, "maturity": name, "T": T, "K": float(K_), "log_moneyness": float(kk), "geometric_vol": float(g),
                         "exact_vol": float(e), "error_bp": float((g - e) * 1e4)})
    return pd.DataFrame(rows)


def table6_summary(df: pd.DataFrame) -> dict:
    """Per maturity: max |error| over the paper's near-the-money strike range, error at the 20 % OTM strikes, K = 95 for 1 week."""
    F, m = config.EXP8_F, config.EXP8_TABLE6_OTM_LOGMONEYNESS
    out = {}
    for name in config.EXP8_TABLE6_T:
        d = df[df.maturity == name].set_index("K").error_bp
        lo, hi = config.EXP8_TABLE6_NEAR[name]
        near = d[(d.index >= lo) & (d.index <= hi)]
        out[name] = {"near_max_abs_bp": float(near.abs().max()), "near_range": [lo, hi],
                     "otm20_put_K_0.8F_bp": float(d.get(0.8 * F, np.nan)), "otm20_call_K_1.2F_bp": float(d.get(1.2 * F, np.nan)),
                     "otm20_put_logmoneyness_bp": float(d.get(round(F * np.exp(-m), 12), np.nan)),
                     "otm20_call_logmoneyness_bp": float(d.get(round(F * np.exp(m), 12), np.nan)),
                     "error_K95_bp": float(d.get(95.0, np.nan)), "error_ATM_bp": float(d.get(F, np.nan))}
    return out


def _loglog_slope(T: np.ndarray, y: np.ndarray) -> float:
    """Slope of log|y| against log T."""
    return float(np.polyfit(np.log(T), np.log(np.abs(np.ravel(y))), 1)[0])


def error_growth_exponent(rho: float) -> dict:
    """Log-log slope of the near-the-money error against T: ATM error and max |error| over EXP8_TABLE6_SLOPE_K."""
    h = config.EXP8_HESTON
    params = heston.HestonParams(h["v0"], h["kappa"], h["theta"], h["xi"], rho)
    F = config.EXP8_F
    K = np.array(config.EXP8_TABLE6_SLOPE_K)
    T = np.array(config.EXP8_TABLE6_T_SLOPE)
    err = np.array([(geodesics.geometric_smile_p_family(np.sqrt(h["v0"]), np.log(K / F), h["xi"] / 2, rho, 0.0)
                     - heston.heston_implied_vols(F, K, t, params)) for t in T]) * 1e4
    atm = np.array([geodesics.geometric_smile_p_family(np.sqrt(h["v0"]), 1e-12, h["xi"] / 2, rho, 0.0)
                    - heston.heston_implied_vols(F, np.array([F]), t, params)[0] for t in T]) * 1e4
    return {"slope_atm": _loglog_slope(T, atm), "slope_max_abs_band": _loglog_slope(T, np.abs(err).max(axis=1)), "T": T.tolist(), "atm_error_bp": atm.tolist()}


def run_table6(rhos: tuple[float, ...]) -> tuple[pd.DataFrame, dict]:
    """Table 6 for the primary correlation and the sensitivity set; returns the primary rows and the aggregated summary."""
    F, m = config.EXP8_F, config.EXP8_TABLE6_OTM_LOGMONEYNESS
    strikes = np.unique(np.round(np.concatenate([config.EXP8_TABLE6_K, [F * np.exp(-m), F * np.exp(m)]]), 12))
    summary, primary = {}, None
    for rho in sorted(set(rhos) | {config.EXP8_TABLE6_RHO}):
        df = table6_rows(rho, strikes)
        summary[str(rho)] = {"by_maturity": table6_summary(df), "error_growth": error_growth_exponent(rho)}
        if rho == config.EXP8_TABLE6_RHO:
            primary = df
    return primary, summary


def comparison_lines(res: dict) -> list[str]:
    """Measured vs paper numbers, one line per reported quantity."""
    sym, fd, cir, geo, acc = res["symbolic"], res["finite_difference"], res["cir"], res["discretised"], res["solver"]
    t6 = res["table6"][str(config.EXP8_TABLE6_RHO)]["by_maturity"]
    lines = [
        f"eq.(22) symbolic: {sym['eq22_matches']}; Prop. 8 constant-curvature p: {sym['constant_curvature_p']} (paper: p=1, p=2)",
        f"Heston K symbolic matches -xi^2/(2v), rho-free: {all(sym['heston_matches'].values()) and sym['heston_rho_free']}",
        f"K(v0=0.04, xi=0.3): {res['K_v0']:.4f} (paper {config.PAPER_EXP8_K_V0})",
        f"finite-difference |K_FD-K|/scale: {fd['max_scaled_error']:.2e} (paper {config.PAPER_EXP8_FD_TOL:.0e})",
        f"CIR 1-99% range v(t=1): [{cir['1y']['v_lo']:.4f}, {cir['1y']['v_hi']:.4f}] (paper {list(config.PAPER_EXP8_CIR_RANGE)})",
        f"K range: [{cir['1y']['K_at_v_lo']:.2f}, {cir['1y']['K_at_v_hi']:.3f}] (paper {list(config.PAPER_EXP8_K_RANGE)}); spread factor {cir['1y']['spread_factor']:.1f} (paper {config.PAPER_EXP8_SPREAD_FACTOR})",
        f"weekly (K_99%-K_1%)/|K0|: {cir['1w']['curvature_band_over_abs_K0']:.3f}, IQR half-range of v / v0: {cir['1w']['iqr_half_range_over_v0']:.3f}, of K / |K0|: {cir['1w']['curvature_iqr_half_range_over_abs_K0']:.3f} (paper ~{config.PAPER_EXP8_WEEKLY_SPREAD})",
        f"p=1 shooting vs closed form: {res['p1']['max_rel_error']:.1e} (paper {config.PAPER_EXP8_P1_REL_ERR:.0e})",
        f"unit speed error: {acc['unit_speed_max_error']:.1e} (paper {config.PAPER_EXP8_UNIT_SPEED:.0e}); refinement: {acc['refinement_max_rel_change']:.1e} (paper {config.PAPER_EXP8_REFINEMENT:.0e})",
        f"discretised vs shooting: deep OTM max {geo['deep_otm_max_rel_error']:.2%} (paper {config.PAPER_EXP8_DISC_ERR:.2%}), by rho {geo['deep_otm_max_rel_error_by_rho']}; near ATM {geo['near_atm_max_rel_error']:.2%} (paper {config.PAPER_EXP8_DISC_ATM:.1%})",
        f"COS vs Gil-Pelaez: {res['cos']['min_significant_digits_vs_gil_pelaez']:.1f} digits (paper {config.PAPER_EXP8_COS_DIGITS}); MC max |z| {res['cos']['mc_max_abs_z']:.2f}",
    ]
    for name, paper in config.PAPER_EXP8_TABLE6.items():
        m = t6[name]
        lines.append(f"Table 6 rho={config.EXP8_TABLE6_RHO} {name}: near-ATM max |err| {m['near_max_abs_bp']:.1f} bp (paper {paper['near_max_bp']}), 20% OTM put/call "
                     f"{m['otm20_put_K_0.8F_bp']:.1f}/{m['otm20_call_K_1.2F_bp']:.1f} bp (paper {paper['otm20_bp']})")
    for rho, v in res["table6"].items():
        g = v["error_growth"]
        lines.append(f"error growth exponent rho={rho}: ATM {g['slope_atm']:.3f}, band {g['slope_max_abs_band']:.3f} (paper {list(config.PAPER_EXP8_T_EXPONENT)})")
    return lines


def main(full: bool = False, quick: bool = False, out_dir: Path = RESULTS) -> dict:
    """Run experiment 8, write exp8_*.{json,csv,png} to out_dir, print the measured-vs-paper comparison; returns the result dict.

    quick: tiny Monte Carlo, coarse discretised grid and only the primary correlation (smoke runs).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sens_rhos = (config.EXP8_TABLE6_RHO,) if quick else config.EXP8_TABLE6_RHO_SENS
    geo_rhos = (config.EXP8_RHO_NEAR_ATM,) if quick else config.EXP8_RHO_GEODESIC
    LOG.info("config: %s", {k: v for k, v in vars(config).items() if k.startswith(("EXP8_", "PAPER_EXP8_"))})
    n_paths = config.EXP8_MC_PATHS_PAPER if full else (20_000 if quick else config.EXP8_MC_PATHS_RUN)
    n_steps = config.EXP8_DISC_STEPS_PAPER if full else (40 if quick else config.EXP8_DISC_STEPS_RUN)
    timings = {}

    def timed(name: str, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        timings[name] = time.perf_counter() - t0
        return out

    res = {"symbolic": timed("symbolic", symbolic_curvature), "finite_difference": timed("finite_difference", finite_difference_check),
           "cir": timed("cir", cir_curvature_ranges), "p1": timed("p1", p1_closed_form_check), "solver": timed("solver", solver_accuracy)}
    res["fig2d"] = str(figure_2d(out_dir))
    path, res["K_v0"] = figure_3a(out_dir)
    res["fig3a"] = str(path)
    disc = timed("discretised", discretised_vs_shooting, n_steps, geo_rhos)
    res["discretised"] = summarise_discretised(disc)
    res["cos"] = timed("cos", cos_validation, n_paths)
    table, res["table6"] = timed("table6", run_table6, sens_rhos)
    disc.to_csv(out_dir / "exp8_discretised_vs_shooting.csv", index=False)
    table.to_csv(out_dir / "exp8_table6.csv", index=False)
    pd.DataFrame([{"rho": float(r), "maturity": n, **{k: v for k, v in m.items() if k != "near_range"}}
                  for r, v in res["table6"].items() for n, m in v["by_maturity"].items()]).to_csv(out_dir / "exp8_table6_sensitivity.csv", index=False)
    res["timings_s"] = timings
    res["paper"] = {"table6": config.PAPER_EXP8_TABLE6, "cir_range": config.PAPER_EXP8_CIR_RANGE, "k_range": config.PAPER_EXP8_K_RANGE}
    (out_dir / "exp8_summary.json").write_text(json.dumps(res, indent=2, default=str))
    for line in comparison_lines(res):
        print(line)
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="paper-scale Monte Carlo and grids")
    parser.add_argument("--quick", action="store_true", help="tiny settings for smoke runs")
    args = parser.parse_args()
    main(args.full, args.quick)
