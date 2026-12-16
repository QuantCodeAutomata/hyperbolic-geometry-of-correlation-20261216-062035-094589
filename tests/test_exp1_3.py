"""Tests of experiments 1-3: symbolic identities, numerical properties and smoke runs of the mains."""

import json

import numpy as np
import pandas as pd
import pytest

from exp import exp1_hypercycle as e1
from exp import exp2_hagan_xfunction as e2
from exp import exp3_gauge_group as e3
from src import config as cfg


# ------------------------------------------------------------------ experiment 1
def test_exp1_symbolic_metric_and_curvature() -> None:
    res = e1.symbolic_metric()
    assert all(res.values()), res


def test_exp1_symbolic_geodesics_lemma_hypercycle() -> None:
    for fn in (e1.symbolic_geodesic, e1.symbolic_lemma1, e1.symbolic_hypercycle):
        res = fn()
        assert all(res.values()), (fn.__name__, res)


@pytest.mark.parametrize("nu", [1.0, 0.35])
def test_exp1_hypercycle_constancy(nu: float) -> None:
    eta = np.linspace(0.01, 10.0, 400)
    delta = e1.delta_direct(eta, 0.5, -0.4, nu)
    assert np.ptp(delta) < 1e-13 / nu
    assert np.allclose(delta, abs(np.arctanh(-0.4)) / nu, atol=1e-13 / nu)


def test_exp1_subtraction_free_form_is_exactly_constant() -> None:
    eta = np.linspace(0.05, 7.0, 400)
    for rho in (-0.7, -0.3, 0.5):
        assert np.ptp(e1.delta_subtraction_free(eta, rho, 1.0)) <= 2.2e-16


def test_exp1_consequences() -> None:
    eta = np.linspace(0.05, 5.0, 50)
    assert np.all(e1.delta_direct(eta, 0.5, 0.0, 1.0) == 0.0)
    for rho in (-0.6, -0.2, 0.2, 0.6):
        off, _ = e1.hypercycle_offset(eta, 0.5, rho, 1.0)
        assert np.all(np.sign(off) == -np.sign(rho))
    d = [float(e1.delta_subtraction_free(eta[:1], r, 1.0)[0]) for r in (0.9, 0.99, 0.999999)]
    assert d[0] < d[1] < d[2] and d[2] > 7.0


def test_exp1_figure1_grid_precision(tmp_path) -> None:
    rows, lines = e1.figure1_rows()
    by_metric = {r["metric"]: r["measured"] for r in rows}
    assert sum(len(v[0]) for v in lines.values()) == 240
    assert by_metric["max range of delta over lines"] < 1e-13
    assert by_metric["max |delta - |artanh rho||"] < 1e-13
    assert by_metric["delta for |rho|=0.2"] == pytest.approx(0.2027, abs=1e-3)
    assert by_metric["delta for |rho|=0.6"] == pytest.approx(0.6931, abs=1e-3)


def test_exp1_smoke_main(tmp_path) -> None:
    out = e1.run(n_eta=20, out_dir=tmp_path)
    assert all(out["symbolic"].values())
    assert (tmp_path / "exp1_metrics.csv").exists() and (tmp_path / "exp1_fig1.png").exists()
    assert json.loads((tmp_path / "exp1_symbolic.json").read_text())


# ------------------------------------------------------------------ experiment 2
def test_exp2_symbolic_identities() -> None:
    for fn in (e2.symbolic_stationarity, e2.symbolic_prop3, e2.symbolic_arclength):
        res = fn()
        assert all(res.values()), (fn.__name__, res)


def test_exp2_distance_and_proposition3_numerics() -> None:
    rows = {r["metric"]: r["measured"] for r in e2.distance_check() + e2.prop3_check()}
    assert rows["max |nu d_formula - nu d_numeric|"] < 1e-11
    assert rows["max |x_H - decomposition|"] < 1e-11


def test_exp2_rho_zero_even_ratio() -> None:
    rows = {(r["case"], r["metric"]): r["measured"] for r in e2.even_check()}
    assert rows[("rho = 0", "max |z/x_H(z) - (-z)/x_H(-z)|")] < 1e-12
    assert rows[("rho = -0.4", "max |z/x_H(z) - (-z)/x_H(-z)| (skew)")] > 0.1


def test_exp2_error_budget_attribution() -> None:
    K = np.geomspace(60.0, 150.0, 46)
    row = e2.budget_row(100.0, 5.0, 0.3, 0.35, -0.4, (60.0, 150.0), 46)
    assert row["max_bp_prefactor_truncation"] < cfg.PAPER_EXP2_TRUNC_BP
    assert row["max_bp_hagan_vs_exact"] > 100 * row["max_bp_prefactor_truncation"]
    assert row["z_share_at_max"] > 0.9
    s = e2.error_budget(100.0, 5.0, 0.3, 0.35, -0.4, K)
    assert np.all(np.isfinite(s["hagan"]))


def test_exp2_smoke_main(tmp_path) -> None:
    out = e2.run(n_strikes=8, out_dir=tmp_path)
    assert all(out["symbolic"].values())
    assert len(out["budget"]) == len(cfg.EXP2_BUDGET_BETAS) * len(cfg.EXP2_BUDGET_ALPHAS) * len(cfg.EXP2_BUDGET_NUS) * len(cfg.EXP2_BUDGET_K_RANGES)
    assert (tmp_path / "exp2_error_budget.png").exists()


# ------------------------------------------------------------------ experiment 3
def test_exp3_symbolic_psl2r_and_gauge() -> None:
    for fn in (e3.symbolic_psl2r, e3.symbolic_gauge_is_mobius):
        res = fn()
        assert all(res.values()), (fn.__name__, res)


def test_exp3_table2_rows_and_invariance() -> None:
    K = e3.strike_grid()
    rows = e3.table2_rows(K)
    bp = {r["case"]: r["measured"] for r in rows if r["metric"] == "max smile discrepancy [bp]"}
    values = list(bp.values())
    for measured, paper, tol in zip(values, cfg.PAPER_EXP3_TABLE2_BP, (0.06, 0.06, 1e-6, 0.06, 1e-6)):
        assert abs(measured - paper) < tol
    assert all(r["measured"] < 1e-12 for r in rows if r["metric"].startswith("max |d - d'|"))


def test_exp3_convention_reproduces_paper_state() -> None:
    rows = {r["metric"]: r["measured"] for r in e3.convention_rows(e3.strike_grid())}
    assert rows["F' = F_of(A x_F + C)"] == pytest.approx(cfg.PAPER_EXP3_F_PRIME, abs=5e-4)
    assert rows["alpha' = A alpha"] == pytest.approx(cfg.PAPER_EXP3_ALPHA_PRIME)


def test_exp3_observable_subgroups() -> None:
    rows = e3.observable_rows(e3.strike_grid())
    assert all(r["measured"] < 1e-13 for r in rows)


def test_exp3_converse_has_positive_residual() -> None:
    rows = {r["metric"]: r["measured"] for r in e3.converse(e3.strike_grid())}
    best = rows["best residual over (log A, C) [d-space sup norm]"]
    assert 0.1 < best < rows["residual without gauge (A=1, C=0)"]
    assert rows["max |d - d'| under the full action (state and strikes)"] < 1e-12


def test_exp3_smoke_main(tmp_path) -> None:
    out = e3.run(out_dir=tmp_path)
    assert all(out["symbolic"].values())
    table = pd.read_csv(tmp_path / "exp3_metrics.csv")
    assert {"case", "metric", "measured", "paper"} <= set(table.columns)
