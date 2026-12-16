"""Experiment 3: gauge group of SABR parameters (paper Sec. 5, Prop. 5, Table 2).

Run: python -m exp.exp3_gauge_group [--full]
The gauge action (x_F, x_K, alpha) -> (A x_F + C, A x_K + C, A alpha) is a PSL(2,R) isometry of the whitened
chart: all distances d(K) are invariant, while the Black-Scholes smile sigma_BS = |log(F/K)|/d(K) is
invariant only on the observable subgroups.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import minimize

from src import config as cfg
from src.gauge import (gauge_distance_difference, gauge_residual_vs_rho, gauge_smile_discrepancy_bp,
                       gauge_smile_discrepancy_direct_bp, gauge_state, gauge_strikes)
from src.hyperbolic import cev_coordinate, cev_inverse, sabr_distance

LOG = logging.getLogger("exp3")
RESULTS = Path("results")


def symbolic_psl2r() -> dict[str, bool]:
    """Every PSL(2,R) element w = (a z + b)/(c z + d), ad - bc = 1, is an isometry of ds^2 = |dz|^2/(Im z)^2."""
    a, b, c, xi = sp.symbols("a b c xi", real=True)
    eta = sp.Symbol("eta", positive=True)
    zz = sp.Symbol("zz")
    d = (1 + b * c) / a
    z = xi + sp.I * eta
    w = (a * z + b) / (c * z + d)
    abs_cz_d_sq = sp.expand((c * xi + d) ** 2 + c**2 * eta**2)  # |cz + d|^2
    im_w = sp.simplify(sp.im(sp.expand_complex(w)))
    dw_dz = sp.simplify(sp.diff((a * zz + b) / (c * zz + d), zz) - 1 / (c * zz + d) ** 2)
    abs_dw_sq = 1 / abs_cz_d_sq**2  # |dw/dz|^2 = 1/|cz + d|^4
    ratio = sp.simplify(abs_dw_sq / (im_w**2 / eta**2))  # pullback of |dw|^2/(Im w)^2 over |dz|^2/eta^2
    return {"im_w_equals_eta_over_abs_cz_d_squared": sp.simplify(im_w - eta / abs_cz_d_sq) == 0,
            "dw_dz_equals_inverse_square": dw_dz == 0,
            "pullback_ratio_is_one": ratio == 1}


def symbolic_gauge_is_mobius() -> dict[str, bool]:
    """The gauge action in the whitened chart is M(A, C/sqrt(1-rho^2)) = [[sqrt(A), C'/sqrt(A)], [0, 1/sqrt(A)]]."""
    xi, eta, A, C, nu = sp.symbols("xi eta A C nu", positive=True)
    rho = sp.Symbol("rho", real=True)
    s = sp.sqrt(1 - rho**2)
    x, sigma = sp.symbols("x sigma", positive=True)
    xi_of = lambda xx, ss: (xx - rho * ss / nu) / s  # noqa: E731
    xi_new = sp.simplify(xi_of(A * x + C, A * sigma) - (A * xi_of(x, sigma) + C / s))
    eta_new = sp.simplify(A * sigma / nu - A * (sigma / nu))
    w = xi + sp.I * eta
    mob = (sp.sqrt(A) * w + (C / s) / sp.sqrt(A)) / (1 / sp.sqrt(A))
    return {"whitened_chart_action": xi_new == 0 and eta_new == 0,
            "mobius_matrix_form": sp.simplify(mob - (A * w + C / s)) == 0,
            "z_invariant": sp.simplify((nu / (A * sigma)) * (A * x + C - (A * sp.Symbol("xk") + C)) - (nu / sigma) * (x - sp.Symbol("xk"))) == 0}


def strike_grid() -> np.ndarray:
    """46 log-spaced strikes (spacing is not specified in the paper)."""
    return np.geomspace(*cfg.EXP3_K_RANGE, cfg.EXP3_N_STRIKES)


def convention_rows(K: np.ndarray) -> list[dict]:
    """Paper numbers fixing the convention: F' = 389.226, alpha' = 0.425, and |d - d'| over the strike grid."""
    F, a, b, nu, rho, A, C = cfg.EXP3_F, cfg.EXP3_ALPHA, cfg.EXP3_BETA, cfg.EXP3_NU, cfg.EXP3_RHO, cfg.EXP3_A, cfg.EXP3_C
    Fp, ap = gauge_state(F, a, b, A, C)
    dev = np.abs(gauge_distance_difference(F, a, K, b, nu, rho, A, C))
    scale = float(cev_inverse(A * cev_coordinate(F, b), b) / F)
    case = "gauge invariance of d(K), general gauge"
    return [{"case": case, "metric": "F' = F_of(A x_F + C)", "measured": Fp, "paper": cfg.PAPER_EXP3_F_PRIME},
            {"case": case, "metric": "alpha' = A alpha", "measured": ap, "paper": cfg.PAPER_EXP3_ALPHA_PRIME},
            {"case": case, "metric": "max |d(K) - d'(K')| (46 strikes)", "measured": float(dev.max()), "paper": cfg.PAPER_EXP3_PHI_DEV},
            {"case": "F_of(A x) = A^(1/(1-beta)) F_of(x)", "metric": "relative error (C = 0)",
             "measured": abs(scale / A ** (1.0 / (1.0 - b)) - 1.0), "paper": None}]


def table2_rows(K: np.ndarray) -> list[dict]:
    """Table 2 smile discrepancies (bp) and the control check of the bp reconstruction."""
    F, a = cfg.EXP3_F, cfg.EXP3_ALPHA
    rows, control = [], []
    for (label, A, C, beta), paper in zip(cfg.EXP3_TABLE2_ROWS, cfg.PAPER_EXP3_TABLE2_BP):
        nu, rho = (cfg.EXP3_NU_BETA1, cfg.EXP3_RHO_BETA1) if beta == 1.0 else (cfg.EXP3_NU, cfg.EXP3_RHO)
        bp = gauge_smile_discrepancy_bp(F, a, K, beta, nu, rho, A, C)
        direct = gauge_smile_discrepancy_direct_bp(F, a, K, beta, nu, rho, A, C)
        dev = np.abs(gauge_distance_difference(F, a, K, beta, nu, rho, A, C))
        rows.append({"case": f"Table 2: {label} (A={A}, C={C}, beta={beta})", "metric": "max smile discrepancy [bp]",
                     "measured": float(bp.max()), "paper": paper})
        rows.append({"case": f"Table 2: {label} (A={A}, C={C}, beta={beta})", "metric": "max |d - d'| (distance invariance)",
                     "measured": float(dev.max()), "paper": None})
        control.append(float(np.max(np.abs(bp - direct))))
    rows.append({"case": "control check", "metric": "max |bp(direct) - bp(from log(F/K) mismatch)| over rows [bp]",
                 "measured": max(control), "paper": cfg.PAPER_EXP3_CONTROL})
    rows.append({"case": "control check", "metric": "general gauge: bp(direct) - bp(from log(F/K) mismatch) [bp]",
                 "measured": control[0], "paper": cfg.PAPER_EXP3_CONTROL})
    return rows


def observable_rows(K: np.ndarray) -> list[dict]:
    """Observable subgroups: beta = 1 translation F -> e^C F, common factor A^(1/omega) for beta < 1 dilations."""
    F, a, b = cfg.EXP3_F, cfg.EXP3_ALPHA, cfg.EXP3_BETA
    A, C = 2.2, 0.7
    Fp1, _ = gauge_state(F, a, 1.0, 1.0, C)
    Kp1 = gauge_strikes(K, 1.0, 1.0, C)
    Fp, _ = gauge_state(F, a, b, A, 0.0)
    Kp = gauge_strikes(K, b, A, 0.0)
    lg = np.log(Fp / Kp) - np.log(F / K)
    return [{"case": "beta=1 translation", "metric": "max |F'/F - e^C|", "measured": float(abs(Fp1 / F - np.exp(C))), "paper": 0.0},
            {"case": "beta=1 translation", "metric": "max |log(F'/K') - log(F/K)|", "measured": float(np.max(np.abs(np.log(Fp1 / Kp1) - np.log(F / K)))), "paper": 0.0},
            {"case": f"beta={b} dilation A={A}", "metric": "max |F'/F - A^(1/(1-beta))|/A^(1/(1-beta))", "measured": float(abs(Fp / F / A ** (1 / (1 - b)) - 1)), "paper": 0.0},
            {"case": f"beta={b} dilation A={A}", "metric": "max |K'/K - A^(1/(1-beta))|/A^(1/(1-beta))", "measured": float(np.max(np.abs(Kp / K / A ** (1 / (1 - b)) - 1))), "paper": 0.0},
            {"case": f"beta={b} dilation A={A}", "metric": "max |log(F'/K') - log(F/K)|", "measured": float(np.max(np.abs(lg))), "paper": 0.0}]


def converse(K: np.ndarray) -> list[dict]:
    """Converse: best gauge element (log A, C) matching the distances of rho = rho_ref to those of rho = rho_alt.

    Residual = max_K |d_ref(K) - d_alt(K; A x_F + C, A alpha)| in the nu-scaled distance, strikes fixed.
    """
    F, a, b, nu = cfg.EXP3_F, cfg.EXP3_ALPHA, cfg.EXP3_BETA, cfg.EXP3_NU
    rho, rho_alt = cfg.EXP3_RHO, cfg.EXP3_RHO_ALT

    def objective(p: np.ndarray) -> float:
        return gauge_residual_vs_rho(F, a, K, b, nu, rho, rho_alt, p[0], p[1])

    rng = np.random.default_rng(cfg.EXP3_SEED)
    starts = np.column_stack([rng.uniform(*cfg.EXP3_START_LOGA_RANGE, cfg.EXP3_N_STARTS),
                              rng.uniform(*cfg.EXP3_START_C_RANGE, cfg.EXP3_N_STARTS)])
    fits = [minimize(objective, p0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
            for p0 in starts]
    best = min(fits, key=lambda r: r.fun)
    good = [r.fun for r in fits if r.fun < best.fun + 1e-8]
    ref_state = gauge_distance_difference(F, a, K, b, nu, rho, cfg.EXP3_A, cfg.EXP3_C)
    case = f"converse rho={rho} vs rho={rho_alt}"
    return [{"case": case, "metric": "residual without gauge (A=1, C=0)", "measured": objective(np.zeros(2)), "paper": None},
            {"case": case, "metric": "best residual over (log A, C) [d-space sup norm]", "measured": float(best.fun), "paper": cfg.PAPER_EXP3_CONVERSE},
            {"case": case, "metric": "best log A", "measured": float(best.x[0]), "paper": None},
            {"case": case, "metric": "best C", "measured": float(best.x[1]), "paper": None},
            {"case": case, "metric": f"restarts reaching the same minimum (of {len(fits)})", "measured": len(good), "paper": None},
            {"case": "actual gauge element (same rho)", "metric": "max |d - d'| under the full action (state and strikes)", "measured": float(np.max(np.abs(ref_state))), "paper": cfg.PAPER_EXP3_GAUGE_RESIDUAL}]


def run(out_dir: Path = RESULTS) -> dict:
    """Run all checks and write results/exp3_*."""
    out_dir.mkdir(parents=True, exist_ok=True)
    symbolic = {**{"psl2r_" + k: v for k, v in symbolic_psl2r().items()},
                **{"gauge_" + k: v for k, v in symbolic_gauge_is_mobius().items()}}
    assert all(symbolic.values()), {k: v for k, v in symbolic.items() if not v}
    K = strike_grid()
    t2 = table2_rows(K)
    table = pd.DataFrame(convention_rows(K) + t2 + observable_rows(K) + converse(K))
    table.to_csv(out_dir / "exp3_metrics.csv", index=False)
    (out_dir / "exp3_symbolic.json").write_text(json.dumps({k: bool(v) for k, v in symbolic.items()}, indent=1))
    return {"symbolic": symbolic, "table": table}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="accepted for uniformity; the run is already paper-sized")
    parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    LOG.info("config: F=%s alpha=%s nu=%s rho=%s beta=%s A=%s C=%s K=%s n=%d", cfg.EXP3_F, cfg.EXP3_ALPHA, cfg.EXP3_NU,
             cfg.EXP3_RHO, cfg.EXP3_BETA, cfg.EXP3_A, cfg.EXP3_C, cfg.EXP3_K_RANGE, cfg.EXP3_N_STRIKES)
    out = run()
    LOG.info("symbolic checks passed: %d/%d", sum(out["symbolic"].values()), len(out["symbolic"]))
    with pd.option_context("display.width", 250, "display.max_colwidth", 80, "display.float_format", "{:.4g}".format):
        print(out["table"].to_string(index=False))


if __name__ == "__main__":
    main()
