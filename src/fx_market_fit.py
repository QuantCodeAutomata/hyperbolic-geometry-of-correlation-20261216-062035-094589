"""SABR calibration and beta profiling of market FX smiles (paper Sec. 9.1-9.2, Table 7).

Input smiles are DataFrames with the columns of ``data.data_loader.load_fx_smiles``; vols are decimals.
"""

import numpy as np
import pandas as pd

from src.fx_smile import BP, _residuals, five_point_smile, fit_sabr_beta1, profile_beta

BETA_GRID = np.linspace(0.0, 1.0, 11)


def first_per_period(smiles: pd.DataFrame, freq: str) -> pd.DataFrame:
    """First available smile of each calendar period ("W" week, "M" month) per (pair, tenor); rows without a forward are dropped."""
    s = smiles.dropna(subset=["F"]).sort_values("date")
    period = s["date"].dt.to_period(freq)
    out = s.groupby(["pair", "tenor", period], sort=True).head(1)
    return out.sort_values(["pair", "tenor", "date"]).reset_index(drop=True)


def smile_points(row: pd.Series | tuple) -> tuple[np.ndarray, np.ndarray]:
    """Five-point (strikes, vols) of a smile row (10d put, 25d put, ATM, 25d call, 10d call)."""
    return five_point_smile(row.atm, row.rr25, row.bf25, row.rr10, row.bf10, row.F, row.T)


def fit_beta1(smiles: pd.DataFrame, tol_bp: float | None = None) -> pd.DataFrame:
    """Beta = 1 SABR fit of every smile row (paper Sec. 9.1).

    Returns one row per smile: pair, tenor, T, alpha, nu, rho, nu2T, rms_bp, max_abs_res_bp and tol_bp. The tolerance
    is the row's ``tol_proxy`` unless ``tol_bp`` replaces it (sensitivity); ``within_tol`` means all five
    residuals are at most the tolerance.
    """
    rows = []
    for r in smiles.itertuples(index=False):
        strikes, vols = smile_points(r)
        (alpha, nu, rho), rms = fit_sabr_beta1(strikes, vols, r.F, r.T)
        max_res = float(np.max(np.abs(_residuals(np.array([alpha, nu, rho]), 1.0, strikes, vols, r.F, r.T))))
        tol = r.tol_proxy / BP if tol_bp is None else tol_bp
        rows.append(
            {
                "date": r.date, "pair": r.pair, "tenor": r.tenor, "T": r.T, "alpha": alpha, "nu": nu, "rho": rho,
                "nu2T": nu**2 * r.T, "rms_bp": rms / BP, "max_abs_res_bp": max_res / BP, "tol_bp": tol,
                "within_tol": max_res / BP <= tol,
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def profile_smiles(smiles: pd.DataFrame, beta_grid: np.ndarray = BETA_GRID) -> dict[str, np.ndarray | pd.DataFrame]:
    """Beta profile of every smile row (paper Sec. 9.2): (alpha, nu, rho) re-fitted at each beta of the grid.

    Returns the meta frame (date, pair, tenor, tol_bp = tol_proxy in bp) and (n_smiles, n_beta) arrays ``rms_bp``,
    ``max_abs_res_bp`` (largest of the five absolute residuals), ``rho`` and ``nu2T``.
    """
    meta, rms, mx, rho, nu2T = [], [], [], [], []
    for r in smiles.itertuples(index=False):
        strikes, vols = smile_points(r)
        prof = profile_beta(strikes, vols, r.F, r.T, beta_grid)
        res = [
            np.max(np.abs(_residuals(np.array([a, n, p]), b, strikes, vols, r.F, r.T)))
            for b, a, n, p in zip(prof.beta, prof.alpha, prof.nu, prof.rho)
        ]
        meta.append({"date": r.date, "pair": r.pair, "tenor": r.tenor, "tol_bp": r.tol_proxy / BP})
        rms.append(prof.rms / BP)
        mx.append(np.array(res) / BP)
        rho.append(prof.rho)
        nu2T.append(prof.nu2T)
    return {
        "meta": pd.DataFrame(meta), "beta": np.asarray(beta_grid, float), "rms_bp": np.array(rms),
        "max_abs_res_bp": np.array(mx), "rho": np.array(rho), "nu2T": np.array(nu2T),
    }  # fmt: skip


def indistinguishable(
    prof: dict, tolerance: str | float, tol_bp: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(n_smiles, n_beta) boolean mask of grid points within tolerance, and the per-smile "all betas" mask.

    ``tolerance`` = "per_point": every residual within the smile tolerance (``tol_bp`` if given, else the smile's own);
    a number: unweighted RMS at most that many bp.
    """
    if tolerance == "per_point":
        tol = prof["meta"]["tol_bp"].to_numpy()[:, None] if tol_bp is None else tol_bp
        ok = prof["max_abs_res_bp"] <= tol
    else:
        ok = prof["rms_bp"] <= float(tolerance)
    return ok, ok.all(axis=1)


def subset(prof: dict, mask: np.ndarray) -> dict:
    """Profile restricted to the smiles selected by a boolean mask."""
    out = {k: v[mask] for k, v in prof.items() if isinstance(v, np.ndarray) and v.ndim == 2}
    out["meta"] = prof["meta"][mask].reset_index(drop=True)
    out["beta"] = prof["beta"]
    return out
