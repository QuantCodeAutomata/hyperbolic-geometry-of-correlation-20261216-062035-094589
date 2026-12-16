"""Experiment 4: SPD(2) shape space, rho = tanh(distance), refutation of geodesic averaging (paper Sec. 3, Table 3).

Usage: python -m exp.exp4_spd2_shape [--full]
The experiment is cheap and always runs at paper size; --full is accepted for interface uniformity.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import minimize_scalar

from src import config, regimes, spd

RESULTS = Path("results")
LOG = logging.getLogger("exp4")
MEANS = {"euclid": spd.euclidean_mean, "logeuclid": spd.log_euclidean_mean, "karcher": spd.karcher_mean}


def symbolic_metric() -> dict:
    """Pull back tr(S^-1 dS S^-1 dS) through Eq. 17 symbolically and compare with Eq. 18.

    With D = exp(r/sqrt 2) the inverse map is S = (D/eta) [[xi^2+eta^2, xi], [xi, 1]] (det S = D^2)."""
    r, xi, eta = sp.symbols("r xi eta", positive=True)
    u = (r, xi, eta)
    D = sp.exp(r / sp.sqrt(2))
    S = D / eta * sp.Matrix([[xi**2 + eta**2, xi], [xi, 1]])
    Sinv = S.inv()
    dS = [S.diff(v) for v in u]
    g = sp.Matrix(3, 3, lambda i, j: sp.simplify((Sinv * dS[i] * Sinv * dS[j]).trace()))
    target = sp.diag(1, 2 / eta**2, 2 / eta**2)
    lam = 2 / eta**2
    gauss_k = sp.simplify(-(sp.diff(sp.log(lam), xi, 2) + sp.diff(sp.log(lam), eta, 2)) / (2 * lam))
    return {"metric_matches_eq18": bool(sp.simplify(g - target) == sp.zeros(3, 3)), "shape_gauss_curvature": str(gauss_k),
            "shape_curvature_half_trace_normalisation": str(sp.simplify(2 * gauss_k))}


def finite_difference_metric(rng: np.random.Generator) -> float:
    """Max relative deviation of tr(S^-1 dS S^-1 dS) (central differences of the inverse Eq. 17 map) from Eq. 18."""
    h = config.EXP4_FD_STEP
    worst = 0.0
    for _ in range(config.EXP4_FD_POINTS):
        u = np.array([rng.normal(), rng.uniform(-2, 2), np.exp(rng.normal())])
        v = rng.normal(size=3)
        S = spd.scale_shape_to_spd2(*u)
        dS = (spd.scale_shape_to_spd2(*(u + h * v)) - spd.scale_shape_to_spd2(*(u - h * v))) / (2 * h)
        Sinv = np.linalg.inv(S)
        lhs = np.trace(Sinv @ dS @ Sinv @ dS)
        rhs = v[0] ** 2 + 2.0 * (v[1] ** 2 + v[2] ** 2) / u[2] ** 2
        worst = max(worst, abs(lhs / rhs - 1.0))
    return worst


def distance_decomposition(rng: np.random.Generator, eig_range: tuple[float, float]) -> dict[str, float]:
    """Eq. 19 vs Frobenius log norm on random SPD(2) pairs."""
    A = spd.random_spd(rng, config.EXP4_N_PAIRS, 2, *eig_range)
    B = spd.random_spd(rng, config.EXP4_N_PAIRS, 2, *eig_range)
    d_ai, d_dec = spd.affine_invariant_distance(A, B), spd.spd2_distance_decomposed(A, B)
    return {"eig_range": list(eig_range), "max_abs_error": float(np.abs(d_ai - d_dec).max()),
            "max_rel_error": float((np.abs(d_ai - d_dec) / d_ai).max())}


def distance_to_axis_numeric(xi: float, eta: float) -> float:
    """min over eta' of d_H2((xi, eta), (0, eta')), by bounded Brent search on log eta'."""
    res = minimize_scalar(lambda s: float(spd.hyperbolic_distance_h2(xi, eta, 0.0, np.exp(s))), bounds=(np.log(eta) - 3, np.log(eta) + 3), method="bounded", options={"xatol": 1e-10})
    return float(res.fun)


def rays_and_semicircles() -> dict:
    """Fixed-k semicircle and fixed-rho ray: geometry and distance to the axis {rho = 0} (= |artanh rho|)."""
    k = np.exp(np.linspace(0.0, np.log(config.EXP4_K_FACTOR), config.EXP4_N_K))
    out = {"rays": {}}
    for rho in config.EXP4_RHO_GRID:
        xi, eta = k * rho, k * np.sqrt(1 - rho**2)
        dist = np.arcsinh(np.abs(xi) / eta)  # distance from a point to the geodesic xi = 0 in H2
        numeric = np.array([distance_to_axis_numeric(a, b) for a, b in zip(xi[::8], eta[::8])])
        out["rays"][str(rho)] = {"mean_distance": float(dist.mean()), "std_distance": float(dist.std()), "artanh_rho": float(np.arctanh(rho)),
                                 "tanh_mean_distance": float(np.tanh(dist.mean())), "max_dev_numeric_minimisation": float(np.abs(numeric - np.arctanh(rho)).max()),
                                 "angle_from_vertical_minus_arcsin_rho": float(np.abs(np.arctan2(xi, eta) - np.arcsin(rho)).max())}
    theta = np.linspace(0.3, 2.8, 7)
    xi, eta = 3.0 * np.cos(theta), 3.0 * np.sin(theta)
    d = spd.hyperbolic_distance_h2(xi[:-1], eta[:-1], xi[1:], eta[1:])
    d_total = spd.hyperbolic_distance_h2(xi[0], eta[0], xi[-1], eta[-1])
    out["semicircle_additivity_error"] = float(abs(d.sum() - d_total))
    out["semicircle_radius_error"] = float(np.abs(np.hypot(xi, eta) - 3.0).max())
    return out


def swelling_and_table3(calm_vol: float, ratio: float, dispersion: float, start: int, duration: int) -> dict:
    """Determinant swelling and Table 3 rows for the regime-mixture windows (annualised % risks)."""
    seq = regimes.crisis_indicator(config.EXP4_SEQ_LENGTH, start, duration)
    shares = regimes.window_crisis_shares(seq, config.EXP4_WINDOW, config.EXP4_STRIDE, config.EXP4_N_WINDOWS)
    out = {}
    for p in config.EXP4_ASSETS:
        calm = regimes.regime_covariance(p, calm_vol, dispersion, config.EXP4_RHO_CALM)
        crisis = regimes.regime_covariance(p, calm_vol * ratio, dispersion, config.EXP4_RHO_CRISIS)
        windows = regimes.mixture_covariances(shares, calm, crisis)
        truth = (1 - seq.mean()) * calm + seq.mean() * crisis
        log_det_mean = np.mean(np.linalg.slogdet(windows)[1])
        row = {"swelling": regimes.determinant_swelling(windows)}
        for name, mean in MEANS.items():
            S_bar = mean(windows)
            w = spd.min_variance_weights(S_bar)
            reported = float(spd.portfolio_risk(w, S_bar)) * np.sqrt(regimes.TRADING_DAYS) * 100
            realised = float(spd.portfolio_risk(w, truth)) * np.sqrt(regimes.TRADING_DAYS) * 100
            row[name] = {"reported_pct": reported, "realised_pct": realised, "error_pct": 100 * (realised / reported - 1),
                         "det_ratio_to_geometric_mean": float(np.exp(np.linalg.slogdet(S_bar)[1] - log_det_mean))}
        out[p] = row
    return out


def sensitivity() -> pd.DataFrame:
    """Swelling and Karcher / Euclid errors for alternative volatility / regime-sequence choices."""
    rows = []
    for vol, ratio, disp, start, dur in config.EXP4_SENSITIVITY:
        res = swelling_and_table3(vol, ratio, disp, start, dur)
        row = {"calm_vol": vol, "vol_ratio": ratio, "dispersion": disp, "crisis_start": start, "crisis_days": dur}
        for p, r in res.items():
            row.update({f"swelling_{p}": r["swelling"], **{f"{n}_error_pct_{p}": r[n]["error_pct"] for n in MEANS}})
        rows.append(row)
    return pd.DataFrame(rows)


def log_report(out: dict) -> None:
    """Log measured vs paper numbers."""
    LOG.info("Eq. 18 symbolic: %s", out["symbolic"])
    LOG.info("Eq. 18 finite-difference max relative deviation: %.2e", out["finite_difference_metric_rel_dev"])
    for key, d in out["distance_decomposition"].items():
        LOG.info("Eq. 19 (%s) max abs %.2e max rel %.2e | paper %.2e / %.2e", key, d["max_abs_error"], d["max_rel_error"],
                 config.PAPER_EXP4_DISTANCE_MAX_ABS_ERR, config.PAPER_EXP4_DISTANCE_MAX_REL_ERR)
    for rho, r in out["geometry"]["rays"].items():
        LOG.info("ray rho=%s: mean dist %.6f (artanh %.6f), std %.2e, tanh(mean) %.6f | paper rho=0.9: %.6f, std %.2e", rho,
                 r["mean_distance"], r["artanh_rho"], r["std_distance"], r["tanh_mean_distance"], config.PAPER_EXP4_RHO09_DISTANCE, config.PAPER_EXP4_RAY_STD)
    LOG.info("semicircle additivity error %.2e, radius error %.2e", out["geometry"]["semicircle_additivity_error"], out["geometry"]["semicircle_radius_error"])
    for p, row in out["table3"].items():
        LOG.info("%d assets: det swelling %.3f (paper %.3f); Karcher/log-Euclid det ratio %.6f/%.6f", p, row["swelling"],
                 config.PAPER_EXP4_SWELLING[p], row["karcher"]["det_ratio_to_geometric_mean"], row["logeuclid"]["det_ratio_to_geometric_mean"])
        for name in MEANS:
            m, ref = row[name], config.PAPER_EXP4_TABLE3[p][name]
            LOG.info("  %-9s reported %.2f realised %.2f error %+.1f%% | paper %.2f / %.2f / %+.1f%%", name, m["reported_pct"], m["realised_pct"], m["error_pct"], *ref)


def main(full: bool = False) -> dict:
    """Run experiment 4 and write results/exp4_*."""
    rng = np.random.default_rng(config.EXP4_SEED)
    LOG.info("config: pairs %d eig range %s seed %d; regimes calm vol %.3f ratio %.2f dispersion %.3f, %d windows of %d days, stride %d, crisis [%d, +%d) of %d days",
             config.EXP4_N_PAIRS, config.EXP4_EIG_RANGE, config.EXP4_SEED, config.EXP4_CALM_VOL, config.EXP4_VOL_RATIO, config.EXP4_VOL_DISPERSION,
             config.EXP4_N_WINDOWS, config.EXP4_WINDOW, config.EXP4_STRIDE, config.EXP4_CRISIS_START, config.EXP4_CRISIS_DURATION, config.EXP4_SEQ_LENGTH)
    out = {"symbolic": symbolic_metric(), "finite_difference_metric_rel_dev": finite_difference_metric(rng),
           "distance_decomposition": {"configured_range": distance_decomposition(rng, config.EXP4_EIG_RANGE),
                                      "wide_range_0.01_100": distance_decomposition(rng, (0.01, 100.0))},
           "geometry": rays_and_semicircles(),
           "table3": swelling_and_table3(config.EXP4_CALM_VOL, config.EXP4_VOL_RATIO, config.EXP4_VOL_DISPERSION,
                                         config.EXP4_CRISIS_START, config.EXP4_CRISIS_DURATION)}
    log_report(out)
    sens = sensitivity()
    LOG.info("sensitivity:\n%s", sens.round(2).to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    rows = [{"assets": p, "scheme": n, **row[n]} for p, row in out["table3"].items() for n in MEANS]
    pd.DataFrame(rows).to_csv(RESULTS / "exp4_table3.csv", index=False)
    sens.to_csv(RESULTS / "exp4_sensitivity.csv", index=False)
    (RESULTS / "exp4_summary.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="accepted for interface uniformity (the run is always paper-sized)")
    main(parser.parse_args().full)
