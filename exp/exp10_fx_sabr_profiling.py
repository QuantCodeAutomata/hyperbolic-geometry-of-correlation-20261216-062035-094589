"""Experiment 10 (method-only part): FX delta-strike machinery and SABR beta profiling on synthetic inputs.

FX market smiles are not available, so the market results of the paper are not reproduced here.
Run: python -m exp.exp10_fx_sabr_profiling [--full] [--quick]
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from src import config as cfg
from src.fx_smile import (
    BP,
    five_point_smile,
    forward_delta,
    fit_sabr_beta1,
    profile_beta,
    quotes_from_vol_function,
    strike_from_forward_delta,
)
from src.sabr import hagan_implied_vol, strike_grid

log = logging.getLogger("exp10")
RESULTS = Path(__file__).resolve().parents[1] / "results"


def delta_roundtrip(n: int, seed: int) -> dict:
    """strike(delta) -> delta round trip on random (delta, vol, F, T) cases, calls and puts."""
    rng = np.random.default_rng(seed)
    err = 0.0
    for _ in range(n):
        F, T, sigma = rng.uniform(0.5, 150.0), rng.uniform(0.05, 5.0), rng.uniform(0.03, 0.6)
        is_call = bool(rng.integers(2))
        delta = rng.uniform(0.02, 0.98) * (1.0 if is_call else -1.0)
        K = strike_from_forward_delta(delta, sigma, F, T, is_call)
        err = max(err, abs(forward_delta(K, sigma, F, T, is_call) - delta))
    return {"n_cases": n, "max_abs_delta_error": err}


def five_point_calibration() -> dict:
    """SABR (beta = 1) smile -> market quotes -> five-point strikes/vols -> beta = 1 fit recovers the parameters."""
    F, T = cfg.EXP10_FX_FORWARD, cfg.EXP10_FX_T
    a, b, n, r = cfg.EXP10_FX_THETA
    quotes = quotes_from_vol_function(lambda K: hagan_implied_vol(K, F, T, a, b, n, r), F, T)
    strikes, vols = five_point_smile(
        quotes["atm"], quotes["rr25"], quotes["bf25"], quotes["rr10"], quotes["bf10"], F, T
    )
    model_vols = hagan_implied_vol(strikes, F, T, a, b, n, r)
    params, rms = fit_sabr_beta1(strikes, vols, F, T)
    return {
        "quotes": quotes,
        "strikes": strikes.tolist(),
        "max_vol_mismatch_bp": float(np.max(np.abs(vols - model_vols)) / BP),
        "true_params": [a, n, r],
        "fitted_params": params.tolist(),
        "fit_rms_bp": rms / BP,
        "max_param_error": float(np.max(np.abs(params - np.array([a, n, r])))),
    }


def synthetic_profile(quick: bool) -> dict:
    """Profile the experiment-6 synthetic 13-strike smile: shares of beta grid points within tolerances."""
    theta = np.array(cfg.EXP10_SYNTH_THETA)
    T = cfg.EXP10_SYNTH_T
    K = strike_grid(*cfg.EXP10_SYNTH_K_RANGE, cfg.EXP10_SYNTH_N_STRIKES)
    vols = hagan_implied_vol(K, 1.0, T, *theta)
    prof = profile_beta(K, vols, 1.0, T, np.linspace(0.0, 1.0, cfg.EXP10_BETA_GRID_SIZE))
    shares = {str(tol): prof.share_within(tol * BP) for tol in cfg.EXP10_TOLERANCES_BP}
    return {
        "beta": prof.beta.tolist(),
        "rms_bp": (prof.rms / BP).tolist(),
        "rho": prof.rho.tolist(),
        "nu2T": prof.nu2T.tolist(),
        "shares": shares,
    }


def main(full: bool = False, quick: bool = False, out_dir: Path = RESULTS) -> dict:
    """Run the data-independent checks; writes results/exp10_fx_sabr_profiling.json."""
    t0 = time.time()
    res: dict = {
        "market_data_portion": "NOT RUN: FX market smiles are not available; the market results of the paper "
        "(Table on FX pairs) are not reproduced. Only the method is implemented and tested on "
        "synthetic inputs.",
        "config": {
            "synthetic_theta": list(cfg.EXP10_SYNTH_THETA),
            "T": cfg.EXP10_SYNTH_T,
            "tolerances_bp": list(cfg.EXP10_TOLERANCES_BP),
            "beta_grid_size": cfg.EXP10_BETA_GRID_SIZE,
            "quick": quick,
            "full": full,
        },
    }
    res["delta_roundtrip"] = delta_roundtrip(30 if quick else cfg.EXP10_ROUNDTRIP_CASES, cfg.EXP10_SEED)
    res["five_point_calibration"] = five_point_calibration()
    res["synthetic_profile"] = synthetic_profile(quick)
    res["runtime_s"] = time.time() - t0
    summarize(res)
    out_dir.mkdir(exist_ok=True)
    (out_dir / ("exp10_fx_sabr_profiling_quick.json" if quick else "exp10_fx_sabr_profiling.json")).write_text(
        json.dumps(res, indent=1)
    )
    return res


def summarize(res: dict) -> None:
    """Print measured vs paper numbers."""
    print("\n=== Experiment 10 (method-only): measured vs paper ===")
    print(res["market_data_portion"])
    print(
        f"strike<->delta round trip: max |delta error| {res['delta_roundtrip']['max_abs_delta_error']:.1e} over "
        f"{res['delta_roundtrip']['n_cases']} cases"
    )
    f = res["five_point_calibration"]
    print(
        f"five-point construction: max vol mismatch {f['max_vol_mismatch_bp']:.1e} bp, beta=1 fit recovers "
        f"(alpha, nu, rho) with max error {f['max_param_error']:.1e}, fit RMS {f['fit_rms_bp']:.1e} bp"
    )
    for tol, share in res["synthetic_profile"]["shares"].items():
        print(
            f"synthetic 13-strike smile, share within {tol} bp: {share:.2f} "
            f"(paper {cfg.PAPER_EXP10_SYNTH_SHARES[float(tol)]:.2f})"
        )
    print(f"runtime {res['runtime_s']:.1f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="paper settings (default run already uses them)")
    ap.add_argument("--quick", action="store_true", help="fewer round-trip cases for smoke runs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    main(full=args.full, quick=args.quick)
