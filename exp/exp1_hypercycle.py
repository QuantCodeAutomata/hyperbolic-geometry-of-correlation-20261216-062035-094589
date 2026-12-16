"""Experiment 1: numerical and symbolic verification of the SABR hypercycle theorem (paper Sec. 2-3).

Run: python -m exp.exp1_hypercycle [--full]
Strike lines are hypercycles at constant distance |artanh(rho)|/nu from the reference geodesic.
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sympy as sp  # noqa: E402

from src import config as cfg  # noqa: E402
from src.hyperbolic import distance_to_vertical_geodesic, lemma1_numeric, strike_line_xi, whiten  # noqa: E402

LOG = logging.getLogger("exp1")
RESULTS = Path("results")


# ----------------------------------------------------------------- symbolic part
def symbolic_metric() -> dict[str, bool]:
    """Eq. 5: pull the inverse SABR diffusion matrix back to (xi, eta); curvature and Christoffel symbols."""
    xi, eta, nu = sp.symbols("xi eta nu", positive=True)
    rho = sp.Symbol("rho", real=True)
    beta = sp.Symbol("beta", positive=True)
    F, sig = sp.symbols("F sigma", positive=True)
    a = sp.Matrix([[sig**2 * F**(2 * beta), rho * nu * sig**2 * F**beta],
                   [rho * nu * sig**2 * F**beta, nu**2 * sig**2]])
    g_F = a.inv()
    s = sp.sqrt(1 - rho**2)
    # d(F, sigma)/d(xi, eta): F = ((1-beta) x)^(1/(1-beta)), x = s xi + rho eta, sigma = nu eta; dF/dx = F^beta
    J = sp.Matrix([[F**beta * s, F**beta * rho], [0, nu]])
    g_new = sp.simplify((J.T * g_F * J).subs(sig, nu * eta))
    target = sp.diag(1, 1) / (nu**2 * eta**2)
    coords = (xi, eta)
    g = target
    ginv = g.inv()

    def christoffel(k: int, i: int, j: int) -> sp.Expr:
        return sp.simplify(sum(ginv[k, m] * (sp.diff(g[m, i], coords[j]) + sp.diff(g[m, j], coords[i])
                                             - sp.diff(g[i, j], coords[m])) for m in range(2)) / 2)

    gam = {(k, i, j): christoffel(k, i, j) for k in range(2) for i in range(2) for j in range(2)}

    def riemann(r: int, s_: int, m: int, n: int) -> sp.Expr:
        expr = sp.diff(gam[(r, n, s_)], coords[m]) - sp.diff(gam[(r, m, s_)], coords[n])
        expr += sum(gam[(r, m, lam)] * gam[(lam, n, s_)] - gam[(r, n, lam)] * gam[(lam, m, s_)] for lam in range(2))
        return expr

    ric = sp.Matrix(2, 2, lambda s_, n: sp.simplify(sum(riemann(r, s_, r, n) for r in range(2))))
    scal = sp.simplify(sum(ginv[i, j] * ric[i, j] for i in range(2) for j in range(2)))
    return {
        "pullback_equals_eq5": bool(sp.simplify(g_new - target) == sp.zeros(2, 2)),
        "gamma_xi_xi_eta": sp.simplify(gam[(0, 0, 1)] + 1 / eta) == 0,
        "gamma_eta_xi_xi": sp.simplify(gam[(1, 0, 0)] - 1 / eta) == 0,
        "gamma_eta_eta_eta": sp.simplify(gam[(1, 1, 1)] + 1 / eta) == 0,
        "other_christoffel_zero": all(sp.simplify(v) == 0 for k, v in gam.items()
                                      if k not in {(0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 1, 1)}),
        "ricci_equals_minus_nu2_g": sp.simplify(ric + nu**2 * g) == sp.zeros(2, 2),
        "scalar_curvature_minus_2nu2": sp.simplify(scal + 2 * nu**2) == 0,
        "gaussian_curvature_minus_nu2": sp.simplify(scal / 2 + nu**2) == 0,
    }


def symbolic_geodesic() -> dict[str, bool]:
    """Semicircles xi = c + r tanh(nu t), eta = r sech(nu t) solve the geodesic equations with unit speed."""
    t, c, r, nu = sp.symbols("t c r nu", positive=True)
    xi_t = c + r * sp.tanh(nu * t)
    eta_t = r / sp.cosh(nu * t)
    d = sp.diff
    res_xi = d(xi_t, t, 2) - 2 * d(xi_t, t) * d(eta_t, t) / eta_t
    res_eta = d(eta_t, t, 2) + (d(xi_t, t) ** 2 - d(eta_t, t) ** 2) / eta_t
    speed2 = (d(xi_t, t) ** 2 + d(eta_t, t) ** 2) / (nu**2 * eta_t**2)
    radius = (xi_t - c) ** 2 + eta_t**2 - r**2
    return {
        "geodesic_residual_xi_zero": sp.simplify(res_xi.rewrite(sp.exp)) == 0,
        "geodesic_residual_eta_zero": sp.simplify(res_eta.rewrite(sp.exp)) == 0,
        "unit_speed": sp.simplify(speed2.rewrite(sp.exp)) == 1,
        "on_semicircle": sp.simplify(radius.rewrite(sp.exp)) == 0,
    }


def symbolic_lemma1() -> dict[str, bool]:
    """Lemma 1 (Eq. 9): minimiser t* = sqrt((xi-c)^2 + eta^2) and sinh d_min = |xi-c|/eta."""
    dx, eta, t = sp.symbols("dx eta t", positive=True)
    cosh_d = 1 + (dx**2 + (eta - t) ** 2) / (2 * eta * t)
    t_star = sp.sqrt(dx**2 + eta**2)
    stationary = sp.simplify(sp.diff(cosh_d, t).subs(t, t_star)) == 0
    convex = sp.simplify(sp.diff(cosh_d, t, 2).subs(t, t_star)) != 0 and bool(
        sp.simplify(sp.diff(cosh_d, t, 2).subs(t, t_star)).is_positive)
    cosh_min = sp.simplify(cosh_d.subs(t, t_star))
    sinh2 = sp.simplify(cosh_min**2 - 1 - dx**2 / eta**2)
    return {"t_star_stationary": stationary, "second_derivative_positive": convex,
            "sinh2_dmin_equals_dx2_over_eta2": sinh2 == 0, "cosh_dmin_positive": bool(cosh_min.is_positive)}


def symbolic_arcsinh_equals_artanh() -> bool:
    """arcsinh(rho/sqrt(1-rho^2)) = artanh(rho) for |rho| < 1, via sqrt(y^2+1) = 1/sqrt(1-rho^2) and exp of both sides."""
    rho = sp.Symbol("rho", real=True)
    s = sp.Symbol("s", positive=True)  # s^2 = 1 - rho^2
    y = rho / s
    radical = sp.simplify((y**2 + 1).subs(rho**2, 1 - s**2))  # = 1/s^2
    exp_arcsinh_sq = sp.simplify(((rho + 1) / s) ** 2).subs(s**2, 1 - rho**2)  # (y + sqrt(y^2+1))^2
    exp_artanh_sq = (1 + rho) / (1 - rho)  # exp(2 artanh rho)
    return sp.simplify(radical - 1 / s**2) == 0 and sp.simplify(exp_arcsinh_sq - exp_artanh_sq) == 0


def symbolic_hypercycle() -> dict[str, bool]:
    """Strike line (Eq. 7) and the offset/ratio forms of u: sinh(delta) = |rho|/sqrt(1-rho^2), delta = artanh|rho|."""
    eta, x_K = sp.symbols("eta x_K", positive=True)
    rho = sp.Symbol("rho", real=True)
    s = sp.sqrt(1 - rho**2)
    xi_line = (x_K - rho * eta) / s
    c = x_K / s
    offset = sp.simplify(xi_line - c)
    u = sp.simplify(offset / eta)
    arcsinh_ok = symbolic_arcsinh_equals_artanh()
    return {"offset_equals_minus_rho_eta_over_s": sp.simplify(offset + rho * eta / s) == 0,
            "ratio_equals_minus_rho_over_s": sp.simplify(u + rho / s) == 0,
            "arcsinh_form_equals_artanh": arcsinh_ok}


# ----------------------------------------------------------------- numeric part
def hypercycle_offset(eta: np.ndarray, x_K: float, rho: float, nu: float) -> tuple[np.ndarray, np.ndarray]:
    """Whitened (xi, eta_w) of the strike line points (x_K, sigma = nu eta) and the reference c = x_K/sqrt(1-rho^2)."""
    xi, eta_w = whiten(np.full_like(eta, x_K), nu * eta, nu, rho)
    return xi - x_K / np.sqrt(1.0 - rho**2), eta_w


def delta_direct(eta: np.ndarray, x_K: float, rho: float, nu: float) -> np.ndarray:
    """delta = arcsinh(|xi - c|/eta)/nu with a direct subtraction xi - c (rounding-limited)."""
    off, eta_w = hypercycle_offset(eta, x_K, rho, nu)
    return np.arcsinh(np.abs(off / eta_w)) / nu


def delta_subtraction_free(eta: np.ndarray, rho: float, nu: float) -> np.ndarray:
    """delta from the closed form u = -rho/sqrt(1-rho^2), which has no subtraction and no eta dependence."""
    u = np.full_like(eta, -rho / np.sqrt(1.0 - rho**2))
    return np.arcsinh(np.abs(u)) / nu


def make_grid(lo: float, hi: float, n: int, kind: str) -> np.ndarray:
    """Linear or logarithmic eta grid."""
    return np.linspace(lo, hi, n) if kind == "lin" else np.geomspace(lo, hi, n)


def spread(delta: np.ndarray) -> dict[str, float]:
    """std and range (max - min) of a delta series."""
    return {"std": float(np.std(delta)), "range": float(np.ptp(delta))}


def precision_table(n_eta: int) -> list[dict]:
    """Rows: (case, metric, measured, paper) for the precision claims of Sec. 3."""
    rows: list[dict] = []
    lo, hi = cfg.EXP1_ETA_RANGE_PRECISION
    for nu in (cfg.EXP1_NU_UNIT, cfg.EXP1_NU_SCALED):
        for kind in ("lin", "log"):
            eta = make_grid(lo, hi, n_eta, kind)
            exact = abs(np.arctanh(cfg.EXP1_RHO_PRECISION)) / nu
            d = delta_direct(eta, cfg.EXP1_X_K_PRECISION, cfg.EXP1_RHO_PRECISION, nu)
            sp_ = spread(d)
            case = f"precision nu={nu} {kind}-grid rho={cfg.EXP1_RHO_PRECISION}"
            rows += [
                {"case": case, "metric": "std delta (direct subtraction)", "measured": sp_["std"],
                 "paper": cfg.PAPER_EXP1_STD_DELTA if nu == 1.0 else None},
                {"case": case, "metric": "range delta (direct subtraction)", "measured": sp_["range"],
                 "paper": cfg.PAPER_EXP1_RANGE_DELTA if nu == 1.0 else None},
                {"case": case, "metric": "max |delta - |artanh rho|/nu|", "measured": float(np.max(np.abs(d - exact))),
                 "paper": None},
            ]
    return rows


def figure1_rows() -> tuple[list[dict], dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Fig. 1 grids: spread and deviation from |artanh rho| over 4 lines x 60 points (nu = 1)."""
    lo, hi = cfg.EXP1_ETA_RANGE_FIG
    eta = np.linspace(lo, hi, cfg.EXP1_N_POINTS_FIG)
    lines, ranges, devs = {}, [], []
    for rho in cfg.EXP1_RHOS_FIG:
        off, eta_w = hypercycle_offset(eta, cfg.EXP1_X_K_FIG, rho, cfg.EXP1_NU_UNIT)
        delta = np.arcsinh(np.abs(off) / eta_w)
        lines[rho] = (eta, off, delta)
        ranges.append(float(np.ptp(delta)))
        devs.append(np.abs(delta - abs(np.arctanh(rho))))
    n_pts = len(cfg.EXP1_RHOS_FIG) * cfg.EXP1_N_POINTS_FIG
    case = f"Fig.1 grids ({n_pts} points)"
    rows = [{"case": case, "metric": "max range of delta over lines", "measured": max(ranges),
             "paper": cfg.PAPER_EXP1_FIG_RANGE},
            {"case": case, "metric": "max |delta - |artanh rho||", "measured": float(np.max(devs)),
             "paper": cfg.PAPER_EXP1_FIG_MAX_DEV}]
    for rho in (0.2, 0.6):
        rows.append({"case": case, "metric": f"delta for |rho|={rho}", "measured": float(lines[rho][2].mean()),
                     "paper": round(float(np.arctanh(rho)), 2)})
    return rows, lines


def independent_check_rows() -> list[dict]:
    """Independent check: different grids (6 and 400 points, eta in 0.05..7), several x_K and rho."""
    lo, hi = cfg.EXP1_INDEP_ETA_RANGE
    spreads, free_spreads = [], []
    for n in cfg.EXP1_INDEP_GRID_SIZES:
        eta = np.linspace(lo, hi, n)
        for x_K, rhos in cfg.EXP1_INDEP_CASES:
            for rho in rhos:
                spreads.append(float(np.ptp(delta_direct(eta, x_K, rho, cfg.EXP1_NU_UNIT))))
                free_spreads.append(float(np.ptp(delta_subtraction_free(eta, rho, cfg.EXP1_NU_UNIT))))
    case = f"independent check ({len(spreads)} cases)"
    return [{"case": case, "metric": "max spread, direct subtraction", "measured": max(spreads),
             "paper": cfg.PAPER_EXP1_INDEP_SPREAD},
            {"case": case, "metric": "max spread, subtraction-free", "measured": max(free_spreads),
             "paper": cfg.PAPER_EXP1_FREE_SPREAD}]


def consequence_rows() -> list[dict]:
    """Consequences: rho = 0 <=> delta = 0, sign(rho) fixes the side, |rho| -> 1 gives delta -> infinity."""
    eta = np.linspace(0.05, 5.0, 50)
    nu = cfg.EXP1_NU_SCALED
    off0, _ = hypercycle_offset(eta, cfg.EXP1_X_K_FIG, 0.0, nu)
    sides = {rho: int(np.all(np.sign(hypercycle_offset(eta, cfg.EXP1_X_K_FIG, rho, nu)[0]) == -np.sign(rho)))
             for rho in (-0.6, -0.2, 0.2, 0.6)}
    deltas = [float(delta_subtraction_free(eta[:1], r, 1.0)[0]) for r in (0.9, 0.99, 0.999, 0.9999)]
    return [{"case": "consequences", "metric": "max |delta| at rho = 0", "measured": float(np.max(np.abs(off0))), "paper": 0.0},
            {"case": "consequences", "metric": "side of geodesic = -sign(rho) (all lines)", "measured": min(sides.values()),
             "paper": 1},
            {"case": "consequences", "metric": "delta(|rho|=0.9999), unit nu (monotone: "
             + str(bool(np.all(np.diff(deltas) > 0))) + ")", "measured": deltas[-1], "paper": None}]


def lemma1_rows() -> list[dict]:
    """Numerical minimisation of cosh d (scipy) against Eq. 9 on a random set of points."""
    rng = np.random.default_rng(cfg.EXP1_SEED)
    pts = np.column_stack([rng.uniform(-3, 3, 50), rng.uniform(0.05, 5, 50), rng.uniform(-3, 3, 50)])
    err_d, err_t = 0.0, 0.0
    for xi, eta, c in pts:
        d_num, t_num = lemma1_numeric(xi, eta, c)
        err_d = max(err_d, abs(d_num - float(distance_to_vertical_geodesic(xi, eta, c))))
        err_t = max(err_t, abs(t_num - np.hypot(xi - c, eta)) / np.hypot(xi - c, eta))
    return [{"case": "Lemma 1 (50 random points)", "metric": "max |d_numeric - arcsinh(|xi-c|/eta)|", "measured": err_d, "paper": None},
            {"case": "Lemma 1 (50 random points)", "metric": "max relative error of t*", "measured": err_t, "paper": None}]


def plot_figure1(lines: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]], path: Path) -> None:
    """Fig. 1: (a) xi - xi_0 along strike lines; (b) measured delta against rho = tanh(delta)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for i, (rho, (eta, off, delta)) in enumerate(lines.items()):
        ax1.plot(eta, off, color=f"C{i}", label=f"rho = {rho:+.1f}")
        ax2.plot(np.full_like(delta, rho), delta, ".", color=f"C{i}", ms=3)
    ax1.set(xlabel="eta", ylabel="xi - xi_0", title="(a) strike lines, x_K = 0.5")
    ax1.legend()
    delta_grid = np.linspace(0, 1.2, 200)
    ax2.plot(np.tanh(delta_grid), delta_grid, "k-", lw=0.8, label="exact rho = tanh(delta)")
    ax2.plot(-np.tanh(delta_grid), delta_grid, "k-", lw=0.8)
    ax2.set(xlabel="rho", ylabel="delta = arcsinh(|xi - xi_0|/eta)", title="(b) measured delta (60 points/line)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(n_eta: int | None = None, out_dir: Path = RESULTS) -> dict:
    """Run all checks, write results/exp1_*.csv|json|png and return the symbolic and numeric tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_eta = n_eta or cfg.EXP1_N_ETA_PRECISION
    symbolic = {**symbolic_metric(), **symbolic_geodesic(), **{"lemma1_" + k: v for k, v in symbolic_lemma1().items()},
                **{"hypercycle_" + k: v for k, v in symbolic_hypercycle().items()}}
    assert all(symbolic.values()), {k: v for k, v in symbolic.items() if not v}
    fig_rows, lines = figure1_rows()
    rows = precision_table(n_eta) + fig_rows + independent_check_rows() + consequence_rows() + lemma1_rows()
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "exp1_metrics.csv", index=False)
    (out_dir / "exp1_symbolic.json").write_text(json.dumps({k: bool(v) for k, v in symbolic.items()}, indent=1))
    plot_figure1(lines, out_dir / "exp1_fig1.png")
    return {"symbolic": symbolic, "table": table}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="paper-size grids (default grids are already cheap)")
    parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    LOG.info("config: nu=%s/%s x_K=%s rho_prec=%s eta=%s n_eta=%d", cfg.EXP1_NU_UNIT, cfg.EXP1_NU_SCALED,
             cfg.EXP1_X_K_PRECISION, cfg.EXP1_RHO_PRECISION, cfg.EXP1_ETA_RANGE_PRECISION, cfg.EXP1_N_ETA_PRECISION)
    out = run()
    LOG.info("symbolic checks passed: %d/%d", sum(out["symbolic"].values()), len(out["symbolic"]))
    with pd.option_context("display.width", 200, "display.max_colwidth", 70, "display.float_format", "{:.3g}".format):
        print(out["table"].to_string(index=False))


if __name__ == "__main__":
    main()
