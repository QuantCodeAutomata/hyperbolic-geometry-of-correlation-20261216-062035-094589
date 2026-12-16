"""Experiment 2: Hagan's x-function as hyperbolic distance (paper Sec. 4, Prop. 3, Remark 4).

Run: python -m exp.exp2_hagan_xfunction [--full]
Checks nu*d = |x_H(z)|, the decomposition x_H = arcsinh((z-rho)/sqrt(1-rho^2)) + artanh(rho), the exact CEV
arc-length identity (Eq. 15) and the error budget of Hagan's leading-order formula.
"""

import argparse
import itertools
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import mpmath as mp  # noqa: E402
import pandas as pd  # noqa: E402
import sympy as sp  # noqa: E402

from exp.exp1_hypercycle import symbolic_arcsinh_equals_artanh  # noqa: E402
from src import config as cfg  # noqa: E402
from src.hyperbolic import (cev_arc_length, cev_arc_length_truncated, cev_coordinate, geometric_smile,  # noqa: E402
                            hagan_smile, optimal_terminal_vol, sabr_distance, sabr_distance_numeric,
                            x_hagan, x_hagan_decomposed)

LOG = logging.getLogger("exp2")
RESULTS = Path("results")
BP = 1e4


# ----------------------------------------------------------------- symbolic part
def symbolic_stationarity() -> dict[str, bool]:
    """Eq. 12-13: stationarity in sigma, sigma*/alpha = sqrt(1 - 2 rho z + z^2), cosh(nu d) = cosh(x_H(z))."""
    alpha, nu, sigma, z = sp.symbols("alpha nu sigma z", positive=True)
    rho = sp.Symbol("rho", real=True)
    u = sp.Symbol("u", real=True)  # u = x_K - x_F
    cosh_d = 1 + (nu**2 * u**2 - 2 * rho * nu * u * (sigma - alpha) + (sigma - alpha) ** 2) / (2 * (1 - rho**2) * alpha * sigma)
    # direct construction from the whitened chart (Eq. 5)
    s = sp.sqrt(1 - rho**2)
    d_xi = (u - rho * (sigma - alpha) / nu) / s
    d_eta = (sigma - alpha) / nu
    direct = 1 + (d_xi**2 + d_eta**2) / (2 * (alpha / nu) * (sigma / nu))
    sigma_star = sp.sqrt(alpha**2 + 2 * rho * alpha * nu * u + nu**2 * u**2)
    stationary = sp.simplify(sp.diff(cosh_d, sigma).subs(sigma, sigma_star))
    solutions = sp.solve(sp.numer(sp.together(sp.diff(cosh_d, sigma))), sigma)
    radical = sp.Symbol("R", positive=True)  # R = sigma*/alpha, R^2 = 1 - 2 rho z + z^2 with z = -nu u/alpha
    r2 = 1 - 2 * rho * z + z**2
    w = (radical - rho + z) / (1 - rho)
    expr = cosh_d.subs({sigma: alpha * radical, u: -alpha * z / nu}) - (w + 1 / w) / 2
    num = sp.numer(sp.together(expr))
    reduced = sp.rem(sp.expand(num), sp.expand(radical**2 - r2), radical)
    return {
        "cosh_d_matches_whitened_chart": sp.simplify(cosh_d - direct) == 0,
        "stationary_at_sigma_star": stationary == 0,
        "sigma_star_is_a_root": any(sp.simplify(sol**2 - sigma_star**2) == 0 for sol in solutions),
        "cosh_nu_d_equals_cosh_xH": sp.simplify(reduced) == 0,
        "sigma_star_over_alpha_squared": sp.simplify(sigma_star**2 / alpha**2 - r2.subs(z, -nu * u / alpha)) == 0,
    }


def symbolic_prop3() -> dict[str, bool]:
    """Proposition 3: equal derivatives 1/sqrt(1 - 2 rho z + z^2) and equal value at z = 0."""
    z = sp.Symbol("z", real=True)
    rho = sp.Symbol("rho", real=True)
    s = sp.sqrt(1 - rho**2)
    rad = sp.sqrt(1 - 2 * rho * z + z**2)
    x_h = sp.log((rad - rho + z) / (1 - rho))
    d_h = sp.simplify(sp.diff(x_h, z) - 1 / rad)
    s_pos = sp.Symbol("s", positive=True)  # s = sqrt(1 - rho^2), so s^2 = 1 - rho^2
    d_dec_form = sp.simplify(sp.diff(sp.asinh((z - rho) / s_pos), z) - 1 / sp.sqrt(s_pos**2 + (z - rho) ** 2))
    identity = sp.expand((1 - rho**2) + (z - rho) ** 2 - (1 - 2 * rho * z + z**2))
    return {
        "dxH_equals_inverse_radical": d_h == 0,
        "ddec_equals_inverse_sqrt_form": d_dec_form == 0,
        "radical_identity": identity == 0,
        "xH_zero_at_origin": sp.simplify(x_h.subs(z, 0)) == 0,
        "arcsinh_rho_over_s_equals_artanh": symbolic_arcsinh_equals_artanh(),
    }


def symbolic_arclength() -> dict[str, bool]:
    """Eq. 15 and the series coefficients 1/24, 1/1920 of Hagan's prefactor."""
    P, L, omega = sp.symbols("P L omega", positive=True)
    F, K = P * sp.exp(L / 2), P * sp.exp(-L / 2)  # F K = P^2, log(F/K) = L
    x_diff = (F**omega - K**omega) / omega
    closed = P**omega * sp.sinh(omega * L / 2) / (omega / 2)
    y = sp.Symbol("y")
    series = sp.series(sp.sinh(y) / y, y, 0, 6).removeO().subs(y, omega * L / 2)
    target = 1 + omega**2 * L**2 / 24 + omega**4 * L**4 / 1920
    return {
        "arc_length_identity": sp.simplify((x_diff - closed).rewrite(sp.exp)) == 0,
        "sinh_series_is_hagan_series": sp.simplify(sp.expand(series - target)) == 0,
    }


# ----------------------------------------------------------------- numeric part
def strike_grid(lo: float, hi: float, n: int) -> np.ndarray:
    """Log-spaced strikes (spacing is not specified in the paper)."""
    return np.geomspace(lo, hi, n)


def distance_check() -> list[dict]:
    """nu*d = |x_H(z)| against the numerical minimisation over the terminal volatility sigma."""
    F, alpha, beta = cfg.EXP2_F, cfg.EXP2_ALPHA, cfg.EXP2_BETA
    K = strike_grid(*cfg.EXP2_K_RANGE, cfg.EXP2_N_STRIKES)
    err_d, err_sigma, n = 0.0, 0.0, 0
    for nu, rho in itertools.product(cfg.EXP2_NU_LIST, cfg.EXP2_RHO_LIST):
        d_formula = sabr_distance(F, alpha, K, beta, nu, rho)
        for k, d_f in zip(K, d_formula):
            d_num, sig = sabr_distance_numeric(F, alpha, k, beta, nu, rho, return_sigma=True)
            err_d = max(err_d, abs(nu * d_f - nu * d_num))
            err_sigma = max(err_sigma, abs(sig - optimal_terminal_vol(F, alpha, k, beta, nu, rho)) / sig)
            n += 1
    case = f"nu*d = |x_H| vs numerical minimisation ({n} cases)"
    return [{"case": case, "metric": "max |nu d_formula - nu d_numeric|", "measured": err_d, "paper": cfg.PAPER_EXP2_DISTANCE_ERR},
            {"case": case, "metric": "max relative |sigma_opt - sigma*|", "measured": err_sigma, "paper": None}]


def prop3_check() -> list[dict]:
    """Proposition 3 on the z x rho grid."""
    z = np.linspace(*cfg.EXP2_Z_RANGE, cfg.EXP2_N_Z)[:, None]
    rho = np.linspace(*cfg.EXP2_RHO_RANGE, cfg.EXP2_N_RHO)[None, :]
    err = np.abs(x_hagan(z, rho) - x_hagan_decomposed(z, rho))
    rel = err / np.maximum(np.abs(x_hagan(z, rho)), 1e-300)
    case = f"Prop. 3 grid {cfg.EXP2_N_Z}x{cfg.EXP2_N_RHO}"
    return [{"case": case, "metric": "max |x_H - decomposition|", "measured": float(err.max()), "paper": cfg.PAPER_EXP2_PROP3_ERR},
            {"case": case, "metric": "median |x_H - decomposition|", "measured": float(np.median(err)), "paper": None},
            {"case": case, "metric": "argmax z at max error", "measured": float(np.broadcast_to(z, err.shape)[np.unravel_index(err.argmax(), err.shape)]),
             "paper": None}]


def arc_length_vs_high_precision(F: float, K: np.ndarray) -> tuple[float, float]:
    """Max relative error of the sinh form and of the direct subtraction x_F - x_K against 50-digit mpmath."""
    err_exact, err_direct = 0.0, 0.0
    with mp.workdps(50):
        for beta in cfg.EXP2_ARC_BETAS:
            om = 1 - mp.mpf(beta)
            for k in K:
                ref = (mp.mpf(F) ** om - mp.mpf(float(k)) ** om) / om
                err_exact = max(err_exact, float(abs(cev_arc_length(F, k, beta) - ref) / abs(ref)))
                direct = cev_coordinate(F, beta) - cev_coordinate(k, beta)
                err_direct = max(err_direct, float(abs(direct - ref) / abs(ref)))
    return err_exact, err_direct


def arc_length_check() -> list[dict]:
    """Eq. 15: exact arc length against x_F - x_K, and truncated series error."""
    F = cfg.EXP2_F
    K = strike_grid(*cfg.EXP2_K_RANGE, cfg.EXP2_N_STRIKES)
    rows, abs_err, rel_err = [], 0.0, 0.0
    for beta in cfg.EXP2_ARC_BETAS:
        diff = cev_coordinate(F, beta) - cev_coordinate(K, beta)
        exact = cev_arc_length(F, K, beta)
        abs_err = max(abs_err, float(np.max(np.abs(exact - diff))))
        rel_err = max(rel_err, float(np.max(np.abs(exact - diff) / np.abs(diff))))
    mp_abs_exact, mp_abs_direct = arc_length_vs_high_precision(F, K)
    case = f"arc-length identity, beta in {cfg.EXP2_ARC_BETAS}"
    rows += [{"case": case, "metric": "max |u_exact - (x_F - x_K)|", "measured": abs_err, "paper": cfg.PAPER_EXP2_ARC_ERR},
             {"case": case, "metric": "max relative residual", "measured": rel_err, "paper": None},
             {"case": case, "metric": "max relative error vs 50-digit value, exact form", "measured": mp_abs_exact, "paper": None},
             {"case": case, "metric": "max relative error vs 50-digit value, direct x_F - x_K", "measured": mp_abs_direct, "paper": None}]
    for beta in cfg.EXP2_BUDGET_BETAS:
        rel = np.abs(cev_arc_length_truncated(F, K, beta) / cev_arc_length(F, K, beta) - 1.0)
        rows.append({"case": f"truncated series, beta={beta}", "metric": "max relative error of u (K in range)",
                     "measured": float(rel.max()), "paper": None})
    return rows


def even_check() -> list[dict]:
    """Consequence 1: rho = 0 gives x_H = arcsinh(z) and z/x_H(z) even in z."""
    z = np.linspace(0.05, 8.0, 400)
    ratio = lambda zz, r: zz / x_hagan(zz, r)  # noqa: E731
    return [{"case": "rho = 0", "metric": "max |x_H(z) - arcsinh z|", "measured": float(np.max(np.abs(x_hagan(z, 0.0) - np.arcsinh(z)))), "paper": 0.0},
            {"case": "rho = 0", "metric": "max |z/x_H(z) - (-z)/x_H(-z)|", "measured": float(np.max(np.abs(ratio(z, 0.0) - ratio(-z, 0.0)))), "paper": 0.0},
            {"case": "rho = -0.4", "metric": "max |z/x_H(z) - (-z)/x_H(-z)| (skew)", "measured": float(np.max(np.abs(ratio(z, -0.4) - ratio(-z, -0.4)))), "paper": None}]


def error_budget(F: float, alpha: float, beta: float, nu: float, rho: float, K: np.ndarray) -> dict[str, np.ndarray]:
    """Smile variants in vol units: exact geodesic (a), truncated prefactor only (b), Hagan leading (c), truncated u in z (c')."""
    exact = geometric_smile(F, K, alpha, beta, nu, rho)
    return {"exact": exact,
            "prefactor_only": hagan_smile(F, K, alpha, beta, nu, rho, "truncated", "exact"),
            "hagan": hagan_smile(F, K, alpha, beta, nu, rho, "truncated", "leading"),
            "hagan_trunc_z": hagan_smile(F, K, alpha, beta, nu, rho, "truncated", "truncated")}


def budget_row(F: float, alpha: float, beta: float, nu: float, rho: float, k_range: tuple[float, float], n: int) -> dict:
    """Per parameter set: bp errors of the three variants and the share attributable to the z-substitution."""
    K = strike_grid(*k_range, n)
    s = error_budget(F, alpha, beta, nu, rho, K)
    total = BP * np.abs(s["hagan"] - s["exact"])
    pref = BP * np.abs(s["prefactor_only"] - s["exact"])
    z_part = BP * np.abs(s["hagan"] - s["prefactor_only"])
    ztr = BP * np.abs(s["hagan_trunc_z"] - s["exact"])
    i = int(total.argmax())
    return {"beta": beta, "alpha": alpha, "nu": nu, "rho": rho, "K_lo": k_range[0], "K_hi": k_range[1],
            "atm_vol_pct": 100 * float(geometric_smile(F, F * 1.0001, alpha, beta, nu, rho)),
            "max_bp_prefactor_truncation": float(pref.max()),
            "max_bp_hagan_vs_exact": float(total[i]),
            "bp_from_z_substitution_at_max": float(z_part[i]),
            "z_share_at_max": float(z_part[i] / total[i]) if total[i] > 0 else float("nan"),
            "max_bp_z_substitution": float(z_part.max()),
            "max_bp_truncated_u_in_z": float(ztr.max()),
            "strike_at_max": float(K[i])}


def budget_table(n: int) -> pd.DataFrame:
    """Sensitivity of the Remark 4 error budget over beta, alpha, nu and strike ranges."""
    rows = [budget_row(cfg.EXP2_F, a, b, nu, cfg.EXP2_BUDGET_RHO, kr, n)
            for b, a, nu, kr in itertools.product(cfg.EXP2_BUDGET_BETAS, cfg.EXP2_BUDGET_ALPHAS,
                                                  cfg.EXP2_BUDGET_NUS, cfg.EXP2_BUDGET_K_RANGES)]
    return pd.DataFrame(rows)


def plot_budget(path: Path) -> None:
    """Smile error (bp) of Hagan's formula and its z-substitution part against log-moneyness (reference set)."""
    F, beta, nu = cfg.EXP2_F, cfg.EXP2_BUDGET_BETAS[0], cfg.EXP2_BUDGET_NUS[0]
    alpha = cfg.EXP2_BUDGET_ALPHAS[-1]
    K = strike_grid(*cfg.EXP2_BUDGET_K_RANGES[-1], 200)
    s = error_budget(F, alpha, beta, nu, cfg.EXP2_BUDGET_RHO, K)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(np.log(K / F), BP * (s["hagan"] - s["exact"]), label="Hagan vs exact geodesic")
    ax.plot(np.log(K / F), BP * (s["prefactor_only"] - s["exact"]), label="truncated prefactor only")
    ax.plot(np.log(K / F), BP * (s["hagan"] - s["prefactor_only"]), "--", label="z-substitution part")
    ax.set(xlabel="log(K/F)", ylabel="bp of implied vol", title=f"beta={beta}, alpha={alpha}, nu={nu}, rho={cfg.EXP2_BUDGET_RHO}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(n_strikes: int | None = None, out_dir: Path = RESULTS) -> dict:
    """Run all checks and write results/exp2_*."""
    out_dir.mkdir(parents=True, exist_ok=True)
    symbolic = {**symbolic_stationarity(), **{"prop3_" + k: v for k, v in symbolic_prop3().items()},
                **{"arc_" + k: v for k, v in symbolic_arclength().items()}}
    assert all(symbolic.values()), {k: v for k, v in symbolic.items() if not v}
    rows = distance_check() + prop3_check() + arc_length_check() + even_check()
    table = pd.DataFrame(rows)
    budget = budget_table(n_strikes or cfg.EXP2_N_STRIKES_RUN)
    table.to_csv(out_dir / "exp2_metrics.csv", index=False)
    budget.to_csv(out_dir / "exp2_error_budget.csv", index=False)
    (out_dir / "exp2_symbolic.json").write_text(json.dumps({k: bool(v) for k, v in symbolic.items()}, indent=1))
    plot_budget(out_dir / "exp2_error_budget.png")
    return {"symbolic": symbolic, "table": table, "budget": budget}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="paper-size strike grid")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    n = cfg.EXP2_N_STRIKES_PAPER if args.full else cfg.EXP2_N_STRIKES_RUN
    LOG.info("config: F=%s alpha=%s beta=%s nu=%s rho=%s K=%s n_strikes=%d", cfg.EXP2_F, cfg.EXP2_ALPHA, cfg.EXP2_BETA,
             cfg.EXP2_NU_LIST, cfg.EXP2_RHO_LIST, cfg.EXP2_K_RANGE, n)
    out = run(n)
    LOG.info("symbolic checks passed: %d/%d", sum(out["symbolic"].values()), len(out["symbolic"]))
    LOG.info("paper: truncation < %s bp (beta >= 0.3); Hagan discrepancy %s bp of which %s bp from z",
             cfg.PAPER_EXP2_TRUNC_BP, cfg.PAPER_EXP2_TOTAL_BP, cfg.PAPER_EXP2_Z_BP)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60, "display.float_format", "{:.3g}".format):
        print(out["table"].to_string(index=False))
        print(out["budget"].to_string(index=False))


if __name__ == "__main__":
    main()
