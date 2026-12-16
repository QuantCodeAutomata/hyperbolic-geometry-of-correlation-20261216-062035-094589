"""Experiment 7: natural gradient vs Euclidean gradient vs Levenberg-Marquardt on a noisy SABR smile (paper Sec. 7).

Run: python -m exp.exp7_natural_gradient [--full] [--quick]
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from src import config as cfg
from src.sabr import strike_grid, vega_weights
from src.sabr_calibration import (
    BP,
    Chart,
    OptResult,
    SmileLoss,
    descend,
    direction_theta,
    levenberg_marquardt,
    smile,
    weighted_rms_bp,
)

log = logging.getLogger("exp7")
RESULTS = Path(__file__).resolve().parents[1] / "results"
CHARTS = ("native", "log_artanh")


def make_problem(seed: int = cfg.EXP7_SEED) -> tuple[SmileLoss, np.ndarray, np.ndarray]:
    """Noisy synthetic smile: returns (loss, theta_0, noiseless vols)."""
    theta0 = np.array(cfg.EXP7_THETA0)
    K = strike_grid(*cfg.EXP7_K_RANGE, cfg.EXP7_N_STRIKES)
    clean = smile(theta0, 1.0, K, cfg.EXP7_T)
    obs = clean + cfg.EXP7_NOISE_BP * BP * np.random.default_rng(seed).standard_normal(K.size)
    assert cfg.EXP7_WEIGHTS == "vega"
    loss = SmileLoss(1.0, K, cfg.EXP7_T, obs, vega_weights(1.0, K, cfg.EXP7_T, clean), cfg.EXP7_RHO_BOUND)
    return loss, theta0, clean


def recovery(loss: SmileLoss, res: OptResult, theta0: np.ndarray, clean: np.ndarray) -> dict:
    """Parameter error ||theta_hat - theta_0|| and vega-weighted RMS (bp) of the fitted vs noiseless smile."""
    vols = smile(res.theta, 1.0, loss.K, loss.T)
    return {
        "theta": res.theta.tolist(),
        "loss": res.loss,
        "param_error_l2": float(np.linalg.norm(res.theta - theta0)),
        "smile_rms_vs_truth_bp": weighted_rms_bp(vols, clean, loss.w),
    }


def run_all(
    loss: SmileLoss,
    theta0: np.ndarray,
    clean: np.ndarray,
    start: np.ndarray,
    chart: str,
    ftol: float,
    damping_rel: float,
    max_iter: int,
) -> dict:
    """Run gradient descent, damped natural gradient and LM from one start in one chart."""
    ch = Chart(chart)
    lam = damping_rel * float(np.linalg.eigvalsh(loss.grad_metric(start)[1])[-1])
    out = {}
    t = time.time()
    gd = descend(loss, start, ch, "gradient", ftol=ftol, max_iter=max_iter)
    out["gradient"] = {
        "iterations": gd.iterations,
        "converged": gd.converged,
        "runtime_s": time.time() - t,
        **recovery(loss, gd, theta0, clean),
    }
    t = time.time()
    ng = descend(loss, start, ch, "natural", damping=lam, ftol=ftol, max_iter=max_iter)
    out["natural"] = {
        "iterations": ng.iterations,
        "converged": ng.converged,
        "damping": lam,
        "runtime_s": time.time() - t,
        **recovery(loss, ng, theta0, clean),
    }
    t = time.time()
    lm = levenberg_marquardt(loss, start, ch, cfg.EXP7_LM_TOL, cfg.EXP7_LM_TOL, cfg.EXP7_LM_TOL)
    out["lm"] = {
        "iterations": lm.iterations,
        "nfev": lm.n_loss_evals,
        "converged": lm.converged,
        "runtime_s": time.time() - t,
        **recovery(loss, lm, theta0, clean),
    }
    return out


def random_points(theta0: np.ndarray, n: int, sd: float, seed: int) -> np.ndarray:
    """n admissible points around theta_0: log-normal in (alpha, nu), additive in (beta, rho)."""
    rng = np.random.default_rng(seed)
    pts = np.tile(theta0, (n, 1))
    pts[:, [0, 2]] *= np.exp(sd * rng.standard_normal((n, 2)))
    pts[:, [1, 3]] += sd * rng.standard_normal((n, 2))
    pts[:, 1] = np.clip(pts[:, 1], 0.05, 0.95)
    pts[:, 3] = np.clip(pts[:, 3], -0.95, 0.95)
    return pts


def invariance(loss: SmileLoss, theta0: np.ndarray, n: int, sd: float) -> dict:
    """Cosine and norm ratio of descent directions computed in the log/artanh chart vs the native chart."""
    native, other = Chart("native"), Chart("log_artanh")
    stats = {m: {"cos": [], "ratio": []} for m in ("natural", "gradient")}
    for th in random_points(theta0, n, sd, cfg.EXP7_SEED + 1):
        g, G = loss.grad_metric(th)
        for m in stats:
            d0 = direction_theta(g, G, native, th, m)
            d1 = direction_theta(g, G, other, th, m)
            stats[m]["cos"].append(float(d0 @ d1 / np.linalg.norm(d0) / np.linalg.norm(d1)))
            stats[m]["ratio"].append(float(np.linalg.norm(d1) / np.linalg.norm(d0)))
    return {
        m: {
            "cos_mean": float(np.mean(v["cos"])),
            "cos_min": float(np.min(v["cos"])),
            "max_abs_cos_dev": float(np.max(np.abs(1 - np.array(v["cos"])))),
            "max_abs_ratio_dev": float(np.max(np.abs(np.array(v["ratio"]) - 1))),
            "n_points": n,
        }
        for m, v in stats.items()
    }


def sensitivity(loss: SmileLoss, theta0: np.ndarray, clean: np.ndarray, quick: bool) -> list[dict]:
    """Iteration counts over starts, stopping tolerances and damping levels in both charts."""
    starts = {"headline": cfg.EXP7_START, **cfg.EXP7_START_ALTERNATIVES}
    if quick:
        starts = {"headline": cfg.EXP7_START}
    rows = []
    for name, start in starts.items():
        for chart in CHARTS:
            for ftol in cfg.EXP7_FTOL_SENSITIVITY:
                for damp in cfg.EXP7_DAMPING_SENSITIVITY:
                    r = run_all(loss, theta0, clean, np.array(start), chart, ftol, damp, cfg.EXP7_MAX_ITER)
                    rows.append(
                        {
                            "start": name,
                            "chart": chart,
                            "ftol": ftol,
                            "damping_rel": damp,
                            **{f"{m}_iterations": r[m]["iterations"] for m in r},
                            **{f"{m}_loss": r[m]["loss"] for m in r},
                        }
                    )
    return rows


def main(full: bool = False, quick: bool = False, out_dir: Path = RESULTS) -> dict:
    """Run experiment 7; writes results/exp7_natural_gradient.json and returns the results."""
    t0 = time.time()
    loss, theta0, clean = make_problem()
    max_iter = 300 if quick else cfg.EXP7_MAX_ITER
    res: dict = {
        "config": {
            "theta0": list(theta0),
            "start": list(cfg.EXP7_START),
            "T": cfg.EXP7_T,
            "noise_bp": cfg.EXP7_NOISE_BP,
            "seed": cfg.EXP7_SEED,
            "ftol": cfg.EXP7_FTOL,
            "damping_rel": cfg.EXP7_DAMPING_REL,
            "max_iter": max_iter,
            "weights": cfg.EXP7_WEIGHTS,
            "quick": quick,
            "full": full,
        }
    }
    res["headline"] = {
        c: run_all(loss, theta0, clean, np.array(cfg.EXP7_START), c, cfg.EXP7_FTOL, cfg.EXP7_DAMPING_REL, max_iter)
        for c in CHARTS
    }
    res["invariance"] = invariance(loss, theta0, 20 if quick else cfg.EXP7_INVARIANCE_POINTS, cfg.EXP7_INVARIANCE_SD)
    if not quick:
        res["sensitivity"] = sensitivity(loss, theta0, clean, quick)
    res["runtime_s"] = time.time() - t0
    summarize(res)
    out_dir.mkdir(exist_ok=True)
    (out_dir / ("exp7_natural_gradient_quick.json" if quick else "exp7_natural_gradient.json")).write_text(
        json.dumps(res, indent=1)
    )
    return res


def summarize(res: dict) -> None:
    """Print measured vs paper numbers."""
    P = cfg.PAPER_EXP7
    print("\n=== Experiment 7: measured vs paper ===")
    for chart, r in res["headline"].items():
        for m in ("gradient", "natural", "lm"):
            x = r[m]
            print(
                f"[{chart}] {m:9s} iterations {x['iterations']:6d} (paper {P['iterations'][m]}), loss {x['loss']:.4f}, "
                f"param error {x['param_error_l2']:.3f}, smile RMS vs truth {x['smile_rms_vs_truth_bp']:.2f} bp "
                f"(paper recovery {P['recovery_error'][m]}), {x['runtime_s']:.2f}s, converged={x['converged']}"
            )
    h = res["headline"]
    for m in ("gradient", "natural", "lm"):
        it = [h[c][m]["iterations"] for c in CHARTS]
        print(f"chart iteration ratio {m}: {max(it) / min(it):.2f} (paper {P['chart_iteration_ratio']})")
    for m, v in res["invariance"].items():
        print(
            f"invariance {m}: cos mean {v['cos_mean']:.10f}, min {v['cos_min']:.4f}, max |1-cos| {v['max_abs_cos_dev']:.1e}, "
            f"max |ratio-1| {v['max_abs_ratio_dev']:.1e} over {v['n_points']} points (paper natural 1.0000000000 / "
            f"{P['natural_norm_ratio_dev']:.1e}; gradient mean {P['gradient_cosine_mean']}, min {P['gradient_cosine_min']})"
        )
    for row in res.get("sensitivity", []):
        print(
            f"sensitivity start={row['start']:8s} chart={row['chart']:10s} ftol={row['ftol']:.0e} "
            f"damping_rel={row['damping_rel']:.0e}: GD {row['gradient_iterations']} (loss {row['gradient_loss']:.2f}), "
            f"NG {row['natural_iterations']} (loss {row['natural_loss']:.4f}), "
            f"LM {row['lm_iterations']} (loss {row['lm_loss']:.4f})"
        )
    print(f"runtime {res['runtime_s']:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="paper settings (default run already uses them)")
    ap.add_argument("--quick", action="store_true", help="few iterations/points for smoke runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    main(full=args.full, quick=args.quick)
