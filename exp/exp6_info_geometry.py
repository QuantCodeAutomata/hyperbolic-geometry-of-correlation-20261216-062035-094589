"""Experiment 6: information geometry of SABR calibration (paper Sec. 6, Table 5, Remark 7).

Run: python -m exp.exp6_info_geometry [--full] [--quick]
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from src import config as cfg
from src.sabr import (
    bl_density,
    complex_step_jacobian,
    fisher_metric,
    flat_weights,
    richardson_jacobian,
    smile_fun,
    smile_metric_G,
    soft_direction,
    strike_grid,
    vega_weights,
)
from src.sabr_calibration import beta_range_within, profile_beta_curve, smile, walk_to_deviation, weighted_rms_bp

log = logging.getLogger("exp6")
RESULTS = Path(__file__).resolve().parents[1] / "results"


def _smile_G(theta: np.ndarray, K: np.ndarray, T: float, equal: bool = False) -> np.ndarray:
    """Smile metric at theta with vega weights (default) or equal weights."""
    vols = smile(theta, cfg.EXP6_FORWARD, K, T, cfg.EXP6_TIME_CORRECTION)
    w = flat_weights(K) if equal else vega_weights(cfg.EXP6_FORWARD, K, T, vols)
    return smile_metric_G(theta, cfg.EXP6_FORWARD, K, T, w, cfg.EXP6_TIME_CORRECTION)


def _beta_rho_share(v: np.ndarray) -> float:
    """Squared-norm share of the (beta, rho) components of a unit vector."""
    return float((v[1] ** 2 + v[3] ** 2) / (v @ v))


def derivative_check(theta0: np.ndarray, K: np.ndarray) -> dict:
    """Complex-step vs Richardson Jacobian: max relative disagreement (element-wise)."""
    f = smile_fun(cfg.EXP6_FORWARD, K, cfg.EXP6_T, cfg.EXP6_TIME_CORRECTION)
    Jc, Jr = complex_step_jacobian(f, theta0), richardson_jacobian(f, theta0)
    return {"max_rel_disagreement": float(np.max(np.abs(Jc - Jr) / np.abs(Jc)))}


def fisher_cosines(theta0: np.ndarray, K: np.ndarray, grid: tuple[float, float, int]) -> list[dict]:
    """Cosine between softest eigenvectors of the vega-weighted smile metric and the Fisher-Rao metric."""
    Kg = np.linspace(*grid)
    rows = []
    for T in cfg.EXP6_T_GRID_GEOMETRY:
        _, V1, c1 = soft_direction(_smile_G(theta0, K, T))
        Gf = fisher_metric(theta0, cfg.EXP6_FORWARD, T, Kg, cfg.EXP6_FISHER_F_MIN, cfg.EXP6_TIME_CORRECTION)
        _, V2, c2 = soft_direction(Gf)
        rows.append({"T": T, "cosine": float(abs(V1[:, 0] @ V2[:, 0])), "cond_smile": c1, "cond_fisher": c2})
    return rows


def condition_scan(theta0: np.ndarray) -> list[dict]:
    """Condition numbers of the vega-weighted smile metric over strike sets and maturities."""
    rows = []
    for rng in cfg.EXP6_COND_K_RANGES:
        for n in cfg.EXP6_COND_N_STRIKES:
            K = strike_grid(*rng, n)
            for T in cfg.EXP6_T_GRID_COND:
                _, _, c = soft_direction(_smile_G(theta0, K, T))
                rows.append({"k_lo": rng[0], "k_hi": rng[1], "n_strikes": n, "T": T, "cond": c})
    return rows


def soft_scan(theta0: np.ndarray, K: np.ndarray) -> list[dict]:
    """Softest eigenvector, its (beta, rho) share and condition number for vega and equal weights over T."""
    rows = []
    for T in cfg.EXP6_T_GRID_GEOMETRY:
        row = {"T": T}
        for name, eq in (("vega", False), ("equal", True)):
            _, V, c = soft_direction(_smile_G(theta0, K, T, eq))
            v = V[:, 0] * (-1.0 if V[1, 0] > 0 else 1.0)  # paper sign: beta component negative
            row[f"share_{name}"], row[f"cond_{name}"], row[f"vec_{name}"] = _beta_rho_share(v), c, v.tolist()
        rows.append(row)
    return rows


def multi_tenor(theta0: np.ndarray, K: np.ndarray) -> list[dict]:
    """Single-tenor vs summed multi-tenor smile metric (each tenor vega-weighted, weights sum to 1 per tenor)."""
    rows = []
    for tenors in cfg.EXP6_MULTI_TENORS:
        single = [soft_direction(_smile_G(theta0, K, T))[2] for T in tenors]
        _, V, c = soft_direction(sum(_smile_G(theta0, K, T) for T in tenors))
        rows.append(
            {"tenors": list(tenors), "cond_single": single, "cond_joint": c, "share_joint": _beta_rho_share(V[:, 0])}
        )
    return rows


def table5(theta0: np.ndarray, K: np.ndarray, step: float) -> dict:
    """Table 5: beta range tolerated at 5/10/25 bp along the soft direction and by profiling."""
    F, T = cfg.EXP6_FORWARD, cfg.EXP6_T
    vols = smile(theta0, F, K, T, cfg.EXP6_TIME_CORRECTION)
    w = vega_weights(F, K, T, vols)
    _, V, _ = soft_direction(smile_metric_G(theta0, F, K, T, w, cfg.EXP6_TIME_CORRECTION))
    v = V[:, 0] * (1.0 if V[1, 0] > 0 else -1.0)  # beta increases along +t
    betas = np.append(np.arange(0.0, cfg.EXP6_PROFILE_BETA_MAX, step), cfg.EXP6_PROFILE_BETA_MAX)
    curve = profile_beta_curve(theta0, betas, F, K, T, w, cfg.EXP6_RHO_BOUND, cfg.EXP6_TIME_CORRECTION)
    out = {
        "profile_beta": betas[:: max(1, int(round(0.05 / step)))].tolist(),
        "profile_rms_bp": curve[:: max(1, int(round(0.05 / step)))].tolist(),
        "rows": {},
    }
    for tol in cfg.EXP6_TOLERANCES_BP:
        lo = walk_to_deviation(theta0, v, -1.0, tol, F, K, T, w, cfg.EXP6_RHO_BOUND, cfg.EXP6_TIME_CORRECTION)
        hi = walk_to_deviation(theta0, v, +1.0, tol, F, K, T, w, cfg.EXP6_RHO_BOUND, cfg.EXP6_TIME_CORRECTION)
        prof = beta_range_within(betas, curve, tol)
        t_paper = (cfg.EXP6_PAPER_WALK_BETA_LIMIT - theta0[1]) / v[1]
        dev_paper = weighted_rms_bp(smile(theta0 + t_paper * v, F, K, T, cfg.EXP6_TIME_CORRECTION), vols, w)
        out["rows"][str(tol)] = {
            "soft_dev_at_paper_beta_limit_bp": dev_paper,
            "soft_beta_lo": lo.beta,
            "soft_beta_hi": hi.beta,
            "soft_lo_reached": lo.reached,
            "soft_hi_reached": hi.reached,
            "soft_hi_dev_bp": hi.deviation_bp,
            "profile_beta_lo": prof[0],
            "profile_beta_hi": prof[1],
        }
    return out


def remark7(grid_n: int) -> list[dict]:
    """Count of negative Hagan-implied density points on a uniform strike grid (nu^2 T = 1.25)."""
    theta = np.array(cfg.EXP6_REMARK7_THETA)
    rows = []
    for hi in cfg.EXP6_REMARK7_K_HI_VALUES:
        Kg = np.linspace(cfg.EXP6_REMARK7_K_LO, hi, grid_n)
        f = bl_density(theta, cfg.EXP6_FORWARD, Kg, cfg.EXP6_REMARK7_T, cfg.EXP6_TIME_CORRECTION)
        rows.append(
            {
                "k_lo": cfg.EXP6_REMARK7_K_LO,
                "k_hi": hi,
                "n_grid": grid_n,
                "nu2T": float(theta[2] ** 2 * cfg.EXP6_REMARK7_T),
                "n_negative": int((f < 0).sum()),
                "min_density": float(f.min()),
            }
        )
    return rows


def _fmt(x: float) -> str:
    return f"{x:.3g}"


def main(full: bool = False, quick: bool = False, out_dir: Path = RESULTS) -> dict:
    """Run experiment 6 and write results/exp6_*.json; returns the result dictionary."""
    t0 = time.time()
    theta0 = np.array(cfg.EXP6_THETA0)
    K = strike_grid(*cfg.EXP6_K_RANGE, cfg.EXP6_N_STRIKES)
    step = 0.05 if quick else cfg.EXP6_PROFILE_BETA_STEP
    grid = (cfg.EXP6_FISHER_GRID[0], cfg.EXP6_FISHER_GRID[1], 1500 if quick else cfg.EXP6_FISHER_GRID[2])
    res: dict = {
        "config": {
            "theta0": list(theta0),
            "T": cfg.EXP6_T,
            "n_strikes": cfg.EXP6_N_STRIKES,
            "k_range": list(cfg.EXP6_K_RANGE),
            "time_correction": cfg.EXP6_TIME_CORRECTION,
            "weights": "vega (default), equal where stated",
            "quick": quick,
            "full": full,
        }
    }
    res["derivative_check"] = derivative_check(theta0, K)
    res["fisher_cosines"] = fisher_cosines(theta0, K, grid)
    res["condition_scan"] = condition_scan(theta0)
    res["soft_scan"] = soft_scan(theta0, K)
    res["multi_tenor"] = multi_tenor(theta0, K)
    res["table5"] = table5(theta0, K, step)
    res["remark7"] = remark7(cfg.EXP6_REMARK7_N_GRID)
    res["runtime_s"] = time.time() - t0
    summarize(res)
    out_dir.mkdir(exist_ok=True)
    name = "exp6_info_geometry_quick.json" if quick else "exp6_info_geometry.json"
    (out_dir / name).write_text(json.dumps(res, indent=1))
    return res


def summarize(res: dict) -> None:
    """Print measured vs paper numbers."""
    P = cfg.PAPER_EXP6
    cond = res["condition_scan"]
    c_all = [r["cond"] for r in cond if r["n_strikes"] >= 5]
    c_sub = [r["cond"] for r in cond if cfg.EXP6_COND_COMPARABLE_LO[0] <= r["k_lo"] <= cfg.EXP6_COND_COMPARABLE_LO[1]]
    c_w = [r["cond"] for r in cond if r["n_strikes"] == 13 and r["k_lo"] == 0.6]
    cos = [r["cosine"] for r in res["fisher_cosines"]]
    sv = [r["share_vega"] for r in res["soft_scan"]]
    se = [r["share_equal"] for r in res["soft_scan"]]
    t1 = next(r for r in res["soft_scan"] if r["T"] == 1.0)
    cT = {r["T"]: r["cond_vega"] for r in res["soft_scan"]}
    print("\n=== Experiment 6: measured vs paper ===")
    print(
        f"Richardson vs complex-step max rel. disagreement: {res['derivative_check']['max_rel_disagreement']:.2e} "
        f"(paper {P['fd_cs_rel_disagreement']:.1e})"
    )
    print(f"cos(smile soft, Fisher soft) over T: [{min(cos):.4f}, {max(cos):.4f}] (paper {P['cos_fisher_range']})")
    print(f"cond, all sets (N>=5): [{_fmt(min(c_all))}, {_fmt(max(c_all))}] (paper {P['cond_all_range']})")
    print(
        f"cond, comparable subset (K/F lower end in {cfg.EXP6_COND_COMPARABLE_LO}): "
        f"[{_fmt(min(c_sub))}, {_fmt(max(c_sub))}] (paper {P['cond_all_range']})"
    )
    print(f"cond, wide 13-strike set: [{_fmt(min(c_w))}, {_fmt(max(c_w))}] (paper {P['cond_wide13_range']})")
    print(
        f"cond at T=0.1: {_fmt(cT[0.1])} (paper {_fmt(P['cond_T0.1'])}); T=2: {_fmt(cT[2.0])} (paper {_fmt(P['cond_T2'])})"
    )
    print(
        f"(beta,rho) share vega: [{min(sv):.3f}, {max(sv):.3f}] (paper {P['share_vega_range']}); "
        f"equal: [{min(se):.3f}, {max(se):.3f}] (paper {P['share_equal_range']})"
    )
    print(f"softest eigenvector T=1: {np.round(t1['vec_vega'], 3).tolist()} (paper {P['soft_vector_T1']})")
    for r in res["multi_tenor"]:
        print(
            f"multi-tenor {r['tenors']}: single-tenor cond {[_fmt(c) for c in r['cond_single']]} -> joint "
            f"{_fmt(r['cond_joint'])}, share {r['share_joint']:.3f} (paper {P['multi_tenor_cond']}, {P['multi_tenor_share']})"
        )
    for tol, r in res["table5"]["rows"].items():
        print(
            f"Table 5 @ {tol} bp: soft beta [{r['soft_beta_lo']:.3f}, {r['soft_beta_hi']:.3f}] "
            f"(paper {P['beta_range_soft'][float(tol)]}), dev at beta=0.883: "
            f"{r['soft_dev_at_paper_beta_limit_bp']:.2f} bp; profile [{r['profile_beta_lo']:.3f}, "
            f"{r['profile_beta_hi']:.3f}] (paper {P['beta_range_profile'][float(tol)]})"
        )
    for r in res["remark7"]:
        print(
            f"Remark 7 grid [{r['k_lo']}, {r['k_hi']}]: {r['n_negative']}/{r['n_grid']} negative, min {r['min_density']:.3f} "
            f"(paper {P['remark7_negative_points']}, {P['remark7_min_density']})"
        )
    print(f"runtime {res['runtime_s']:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--full", action="store_true", help="paper settings (default run already uses them; flag kept for uniformity)"
    )
    ap.add_argument("--quick", action="store_true", help="coarse grids for smoke runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    main(full=args.full, quick=args.quick)
