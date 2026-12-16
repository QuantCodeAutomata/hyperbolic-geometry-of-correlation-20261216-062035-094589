"""Experiment 5: geodesic vs linear interpolation of stress scenarios in SPD(n) (paper Sec. 4, Table 4, Fig. 2).

Usage: python -m exp.exp5_stress_interpolation [--full]
The experiment is fast; --full only enlarges the random searches.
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

from src import config, regimes, spd

RESULTS = Path("results")
LOG = logging.getLogger("exp5")


def t_grid() -> np.ndarray:
    """Interpolation grid 0, step, ..., 1."""
    return np.round(np.arange(0.0, 1.0 + 1e-9, config.EXP5_T_STEP), 10)


def endpoints(p: int, ratio: float, dispersion: float) -> tuple[np.ndarray, np.ndarray]:
    """Calm and crisis covariance matrices of p assets (annualised)."""
    calm = regimes.regime_covariance(p, config.EXP5_CALM_VOL, dispersion, config.EXP5_RHO_CALM) * regimes.TRADING_DAYS
    crisis = regimes.regime_covariance(p, config.EXP5_CALM_VOL * ratio, dispersion, config.EXP5_RHO_CRISIS) * regimes.TRADING_DAYS
    return calm, crisis


def risk_quantities(S: np.ndarray) -> dict[str, np.ndarray]:
    """det, minimum-variance vol and VaR99 along a stack of covariances (weights recomputed per matrix)."""
    vol = spd.portfolio_risk(spd.min_variance_weights(S), S)
    return {"det": np.linalg.det(S), "minvol": vol, "var99": config.EXP5_VAR_Z * vol}


def distortion(S0: np.ndarray, S1: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    """(q_lin - q_geo)/q_geo in % along t for det, minimum-variance vol and VaR99."""
    geo = risk_quantities(spd.geodesic(S0, S1, t))
    lin = risk_quantities(spd.linear_path(S0, S1, t))
    return {k: 100.0 * (lin[k] / geo[k] - 1.0) for k in geo}


def table4(ratio: float, dispersion: float) -> dict[str, dict]:
    """Max distortion (%) and argmax t for every quantity and asset count, plus the Fig. 2(b) values."""
    t = t_grid()
    fig_idx = [int(np.argmin(abs(t - x))) for x in config.EXP5_FIG_T]
    out = {}
    for p in config.EXP5_ASSETS:
        d = distortion(*endpoints(p, ratio, dispersion), t)
        for q, v in d.items():
            out[f"{q}_{p}"] = {"max_pct": float(v.max()), "argmax_t": float(t[v.argmax()]), "fig2b_pct": [float(v[i]) for i in fig_idx]}
    return out


def random_pairs(rng: np.random.Generator, size: int, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Two stacks of random SPD matrices (log-uniform eigenvalues in the configured range)."""
    lo, hi = config.EXP5_RANDOM_EIG_RANGE
    return spd.random_spd(rng, size, p, lo, hi), spd.random_spd(rng, size, p, lo, hi)


def convexity(rng: np.random.Generator) -> dict[str, float]:
    """Smallest eigenvalue along the linear path: calm->crisis (5 assets) and random 5x5 pairs.

    lambda_min is concave, hence along the path it stays >= min of the endpoint values."""
    t = t_grid()
    calm, crisis = endpoints(5, config.EXP5_VOL_RATIO, config.EXP5_VOL_DISPERSION)
    daily = np.linalg.eigvalsh(spd.linear_path(calm, crisis, t) / regimes.TRADING_DAYS)[:, 0]
    S0, S1 = random_pairs(rng, config.EXP5_N_PAIRS_CONVEX, 5)
    path = spd.linear_path(S0[:, None], S1[:, None], t[None, :])
    lam = np.linalg.eigvalsh(path)[..., 0]
    endpoint_min = np.minimum(np.linalg.eigvalsh(S0)[:, 0], np.linalg.eigvalsh(S1)[:, 0])
    return {"calm_crisis_min_eig_annual": float(np.linalg.eigvalsh(spd.linear_path(calm, crisis, t))[:, 0].min()),
            "calm_crisis_min_eig_daily": float(daily.min()),
            "random_min_eig": float(lam.min()),
            "random_min_ratio_to_endpoint_min": float((lam.min(axis=1) / endpoint_min).min())}


def hyperbolic_line_residual(S0: np.ndarray, S1: np.ndarray, t: np.ndarray) -> float:
    """Max deviation, over both paths, of the (xi, eta) shape points from the hyperbolic line through
    the shape points of S0 and S1: |P - c| / radius - 1 for the circle centred at c on the xi-axis."""
    _, x0, e0 = spd.spd2_to_scale_shape(S0)
    _, x1, e1 = spd.spd2_to_scale_shape(S1)
    c = (x1**2 + e1**2 - x0**2 - e0**2) / (2.0 * (x1 - x0))
    radius = np.hypot(x0 - c, e0)
    res = 0.0
    for path in (spd.geodesic(S0, S1, t), spd.linear_path(S0, S1, t)):
        _, x, e = spd.spd2_to_scale_shape(path)
        res = max(res, float(np.max(np.abs(np.hypot(x - c, e) / radius - 1.0))))
    return res


def collinearity(rng: np.random.Generator) -> float:
    """Max hyperbolic-line residual over the random SPD(2) pairs."""
    S0, S1 = random_pairs(rng, config.EXP5_N_PAIRS, 2)
    t = t_grid()
    return max(hyperbolic_line_residual(a, b, t) for a, b in zip(S0, S1))


def distance_profile(S0: np.ndarray, S1: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    """Fraction of the total AI distance covered at t, along the geodesic and the linear path."""
    total = spd.affine_invariant_distance(S0, S1)
    return {"geodesic": spd.affine_invariant_distance(S0, spd.geodesic(S0, S1, t)) / total,
            "linear": spd.affine_invariant_distance(S0, spd.linear_path(S0, S1, t)) / total}


def affine_residual(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(max abs, rms) residual of the least-squares affine fit y ~ a t + b."""
    res = y - np.polyval(np.polyfit(t, y, 1), t)
    return float(np.abs(res).max()), float(np.sqrt(np.mean(res**2)))


def constant_speed(rng: np.random.Generator) -> dict:
    """Arc-length linearity of the geodesic and of the linear path (random pairs, and calm->crisis)."""
    t = t_grid()
    S0, S1 = random_pairs(rng, config.EXP5_N_PAIRS, 5)
    geo_abs = [affine_residual(t, spd.affine_invariant_distance(a, spd.geodesic(a, b, t)))[0] for a, b in zip(S0, S1)]
    geo_frac = [affine_residual(t, distance_profile(a, b, t)["geodesic"])[0] for a, b in zip(S0, S1)]
    out = {"geodesic_abs_residual_max_over_pairs": float(max(geo_abs)), "geodesic_frac_residual_max_over_pairs": float(max(geo_frac))}
    idx = [int(np.argmin(abs(t - x))) for x in (0.25, 0.5, 0.75)]
    for p in config.EXP5_ASSETS:
        prof = distance_profile(*endpoints(p, config.EXP5_VOL_RATIO, config.EXP5_VOL_DISPERSION), t)
        mx, rms = affine_residual(t, prof["linear"])
        out[f"calm_crisis_{p}"] = {"linear_fraction_at_0.25_0.5_0.75": [float(prof["linear"][i]) for i in idx],
                                   "linear_affine_residual_max": mx, "linear_affine_residual_rms": rms,
                                   "linear_max_dev_from_identity": float(np.abs(prof["linear"] - t).max())}
    return out


def logdet_affinity(rng: np.random.Generator) -> dict[str, float]:
    """Affine-fit residual (max abs) of log det S(t): geodesic (exactly affine) vs linear path."""
    t = t_grid()
    S0, S1 = random_pairs(rng, config.EXP5_N_PAIRS, 5)
    geo = max(affine_residual(t, np.linalg.slogdet(spd.geodesic(a, b, t))[1])[0] for a, b in zip(S0, S1))
    lin = min(affine_residual(t, np.linalg.slogdet(spd.linear_path(a, b, t))[1])[0] for a, b in zip(S0, S1))
    cal, cri = endpoints(5, config.EXP5_VOL_RATIO, config.EXP5_VOL_DISPERSION)
    return {"geodesic_max_residual": float(geo), "linear_min_residual_over_pairs": float(lin),
            "linear_residual_calm_crisis_5": affine_residual(t, np.linalg.slogdet(spd.linear_path(cal, cri, t))[1])[0]}


def non_monotone(y: np.ndarray, tol: float = 1e-9) -> bool:
    """True if the sequence has both an increase and a decrease larger than tol (relative)."""
    d = np.diff(y) / y[:-1]
    return bool((d > tol).any() and (d < -tol).any())


def remark6_search(rng: np.random.Generator, n_search: int, p: int = 2) -> dict:
    """Random SPD(p) endpoint pairs (eigenvalues log-uniform in [0.01, 100]) whose minimum-variance vol
    (equivalently VaR99, weights recomputed) is non-monotone along BOTH the geodesic and the linear path."""
    t = t_grid()
    S0s, S1s = spd.random_spd(rng, n_search, p, 0.01, 100.0), spd.random_spd(rng, n_search, p, 0.01, 100.0)
    best, count_both, count_geo, count_lin = None, 0, 0, 0
    for a, b in zip(S0s, S1s):
        vg = risk_quantities(spd.geodesic(a, b, t))["minvol"]
        vl = risk_quantities(spd.linear_path(a, b, t))["minvol"]
        ng, nl = non_monotone(vg), non_monotone(vl)
        count_geo, count_lin, count_both = count_geo + ng, count_lin + nl, count_both + (ng and nl)
        if ng and nl:
            bump = min(vg.max() / max(vg[0], vg[-1]), vl.max() / max(vl[0], vl[-1]))
            if best is None or bump > best[0]:
                best = (bump, a, b, t[vg.argmax()], t[vl.argmax()])
    result = {"p": p, "n_pairs": n_search, "frac_geodesic_nonmonotone": count_geo / n_search,
              "frac_linear_nonmonotone": count_lin / n_search, "frac_both_nonmonotone": count_both / n_search}
    if best is not None:
        result.update({"best_bump_ratio": float(best[0]), "S0": best[1].tolist(), "S1": best[2].tolist(),
                       "argmax_t_geodesic": float(best[3]), "argmax_t_linear": float(best[4])})
    return result


def simple_example() -> dict:
    """Closed-form example: S0 = diag(1, 100), S1 = diag(100, 1) (both paths rise then fall)."""
    t = t_grid()
    S0, S1 = np.diag([1.0, 100.0]), np.diag([100.0, 1.0])
    vg = risk_quantities(spd.geodesic(S0, S1, t))["minvol"]
    vl = risk_quantities(spd.linear_path(S0, S1, t))["minvol"]
    return {"S0": S0.tolist(), "S1": S1.tolist(), "geodesic_minvol_t0_t0.5_t1": [float(vg[0]), float(vg[20]), float(vg[-1])],
            "linear_minvol_t0_t0.5_t1": [float(vl[0]), float(vl[20]), float(vl[-1])],
            "both_nonmonotone": non_monotone(vg) and non_monotone(vl)}


def sensitivity() -> pd.DataFrame:
    """Table 4 maxima for a few (volatility ratio, dispersion) choices."""
    rows = []
    for ratio in config.EXP5_SENS_RATIOS:
        for disp in config.EXP5_SENS_DISPERSIONS:
            tb = table4(ratio, disp)
            rows.append({"vol_ratio": ratio, "dispersion": disp, **{f"{k}_max": v["max_pct"] for k, v in tb.items() if not k.startswith("minvol")},
                         **{f"{k}_t": v["argmax_t"] for k, v in tb.items() if not k.startswith("minvol")}})
    return pd.DataFrame(rows)


def plot_fig2(tb: dict, path_a: Path, path_b: Path) -> None:
    """Fig. 2(a): fraction of the distance covered vs t; Fig. 2(b): det and VaR99 distortion at the Fig. 2(b) grid."""
    t = t_grid()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(t, t, "k--", label="geodesic (affine in t)")
    for p, ls in zip(config.EXP5_ASSETS, ("-", ":")):
        prof = distance_profile(*endpoints(p, config.EXP5_VOL_RATIO, config.EXP5_VOL_DISPERSION), t)
        ax.plot(t, prof["linear"], ls, color="tab:red", label=f"linear path, {p} assets")
    ax.set_xlabel("t")
    ax.set_ylabel("fraction of AI distance covered")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path_a, dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.2
    x = np.arange(len(config.EXP5_FIG_T))
    for k, key in enumerate(("det_5", "det_2", "var99_5", "var99_2")):
        ax.bar(x + (k - 1.5) * width, tb[key]["fig2b_pct"], width, label=key.replace("_", ", ") + " assets")
    ax.set_xticks(x, [f"{v:g}" for v in config.EXP5_FIG_T])
    ax.set_xlabel("t")
    ax.set_ylabel("linear vs geodesic distortion (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path_b, dpi=150)
    plt.close(fig)


def log_table4(tb: dict) -> None:
    """Log measured vs paper Table 4 and Fig. 2(b)."""
    for key, (val, at) in config.PAPER_EXP5_TABLE4.items():
        quantity, p = key.rsplit("_", 1)
        m = tb[key]
        LOG.info("Table 4 %-9s measured %.1f%% at t=%.3f | paper %.1f%% at t=%.3f", key, m["max_pct"], m["argmax_t"], val, at)
    for key, paper in config.PAPER_EXP5_FIG2B.items():
        LOG.info("Fig 2b %-8s measured %s | paper %s", key, [round(v) for v in tb[key]["fig2b_pct"]], list(paper))
    for key in ("minvol_2", "minvol_5", "var99_2"):
        LOG.info("max distortion %-9s %.1f%% at t=%.3f", key, tb[key]["max_pct"], tb[key]["argmax_t"])


def main(full: bool = False) -> dict:
    """Run experiment 5 and write results/exp5_*."""
    rng = np.random.default_rng(config.EXP5_SEED)
    LOG.info("vol ratio %.2f, dispersion %.2f, calm vol %.2f, rho %.1f -> %.1f, grid step %.3f, seed %d",
             config.EXP5_VOL_RATIO, config.EXP5_VOL_DISPERSION, config.EXP5_CALM_VOL, config.EXP5_RHO_CALM,
             config.EXP5_RHO_CRISIS, config.EXP5_T_STEP, config.EXP5_SEED)
    tb = table4(config.EXP5_VOL_RATIO, config.EXP5_VOL_DISPERSION)
    out = {"table4": tb, "convexity": convexity(rng), "collinearity_residual": collinearity(rng),
           "constant_speed": constant_speed(rng), "logdet": logdet_affinity(rng),
           "remark6_simple": simple_example(),
           "remark6_search": remark6_search(rng, config.EXP5_N_SEARCH * (5 if full else 1))}
    log_table4(tb)
    LOG.info("convexity %s (paper min eig %.3f)", out["convexity"], config.PAPER_EXP5_MIN_EIGENVALUE)
    LOG.info("collinearity residual %.2e (paper %.1e)", out["collinearity_residual"], config.PAPER_EXP5_COLLINEARITY_RESIDUAL)
    LOG.info("constant speed %s (paper geodesic %.1e, linear %.2f, fractions %s)", json.dumps(out["constant_speed"]),
             config.PAPER_EXP5_AFFINE_RESIDUAL, config.PAPER_EXP5_LINEAR_AFFINE_RESIDUAL, config.PAPER_EXP5_LINEAR_DISTANCE_FRACTION)
    LOG.info("log det affinity %s", out["logdet"])
    LOG.info("Remark 6 simple example %s", out["remark6_simple"])
    LOG.info("Remark 6 search %s", {k: v for k, v in out["remark6_search"].items() if not k.startswith("S")})
    sens = sensitivity()
    LOG.info("sensitivity:\n%s", sens.round(3).to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame({k: {"max_pct": v["max_pct"], "argmax_t": v["argmax_t"], **{f"fig2b_t{t:g}": x for t, x in zip(config.EXP5_FIG_T, v["fig2b_pct"])}}
                  for k, v in tb.items()}).T.to_csv(RESULTS / "exp5_table4.csv", index_label="quantity_assets")
    sens.to_csv(RESULTS / "exp5_sensitivity.csv", index=False)
    (RESULTS / "exp5_summary.json").write_text(json.dumps(out, indent=1))
    plot_fig2(tb, RESULTS / "exp5_fig2a.png", RESULTS / "exp5_fig2b.png")
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="larger random searches")
    main(parser.parse_args().full)
