"""FX-ETF option smile extraction: synthetic round trips on a known SABR smile (no live data), one market-data slice."""

import numpy as np
import pandas as pd
import pytest

from data.data_loader import load_fx_smiles
from src.fx_options import (
    black_chain,
    bracket_expiries,
    delta_point_vols,
    fit_expiry_smile,
    interpolate_tenor,
    otm_vols,
    parity_forward,
    quotes_from_delta_vols,
    smile_quotes,
)
from src.fx_smile import quotes_from_vol_function
from src.sabr import hagan_implied_vol

F0, D0 = 100.0, 0.97
SABR = dict(alpha=0.09, beta=1.0, nu=0.8, rho=-0.25)


def sabr_vol(F: float, T: float):
    return lambda K: hagan_implied_vol(np.asarray(K, float), F, T, SABR["alpha"], SABR["beta"], SABR["nu"], SABR["rho"])


def chain_quotes(T: float, step: float = 1.0, F: float = F0, D: float = D0, invert: bool = False):
    strikes = np.arange(F * 0.8, F * 1.2 + 1e-9, step)
    call, put = black_chain(strikes, sabr_vol(F, T), F, T, D)
    F_hat, D_hat = parity_forward(strikes, call, put, F)
    K, v = otm_vols(strikes, call, put, F_hat, D_hat, T)
    smile = fit_expiry_smile(K, v, F_hat, D_hat, T)
    return smile, smile_quotes(smile, invert=invert), (F_hat, D_hat)


def test_parity_recovers_forward_and_discount() -> None:
    _, _, (F_hat, D_hat) = chain_quotes(0.25)
    assert F_hat == pytest.approx(F0, abs=1e-8) and D_hat == pytest.approx(D0, abs=1e-10)


@pytest.mark.parametrize("T", [1 / 12, 0.25, 1.0])
def test_round_trip_recovers_sabr_quotes(T: float) -> None:
    _, quotes, _ = chain_quotes(T)
    truth = quotes_from_vol_function(sabr_vol(F0, T), F0, T)
    for key, value in truth.items():
        assert quotes[key] == pytest.approx(value, abs=0.002), key  # 20 bp of vol
    assert quotes["rr25"] < 0  # rho < 0: puts richer than calls


def test_inversion_flips_risk_reversals_and_keeps_wings() -> None:
    smile, direct, _ = chain_quotes(0.25)
    inverted = smile_quotes(smile, invert=True)
    assert inverted["rr25"] == pytest.approx(-direct["rr25"], abs=2e-3)
    assert inverted["rr10"] == pytest.approx(-direct["rr10"], abs=3e-3)
    assert inverted["atm"] == pytest.approx(direct["atm"], abs=2e-3)
    assert inverted["bf25"] == pytest.approx(direct["bf25"], abs=2e-3)


def test_wide_strikes_required_for_ten_delta() -> None:
    T = 1.0
    strikes = np.arange(95.0, 106.0, 1.0)
    call, put = black_chain(strikes, sabr_vol(F0, T), F0, T, D0)
    K, v = otm_vols(strikes, call, put, F0, D0, T)
    smile = fit_expiry_smile(K, v, F0, D0, T)
    assert smile is not None and smile_quotes(smile) is None


def test_tick_noise_and_stale_prices_are_filtered() -> None:
    T = 0.25
    strikes = np.arange(80.0, 120.1, 1.0)
    call, put = black_chain(strikes, sabr_vol(F0, T), F0, T, D0)
    call, put = np.round(call / 0.05) * 0.05, np.round(put / 0.05) * 0.05
    call[10] += 0.8  # a stale close far from the smile
    K, v = otm_vols(strikes, call, put, F0, D0, T)
    smile = fit_expiry_smile(K, v, F0, D0, T)
    truth = quotes_from_vol_function(sabr_vol(F0, T), F0, T)
    quotes = smile_quotes(smile)
    assert abs(quotes["atm"] - truth["atm"]) < 0.005 and abs(quotes["rr25"] - truth["rr25"]) < 0.01


def test_variance_interpolation_is_exact_for_flat_term_structure_and_bracketing() -> None:
    q1 = {"atm": 0.08, "rr25": -0.01, "bf25": 0.003, "rr10": -0.02, "bf10": 0.008}
    mid = interpolate_tenor(0.5, 0.25, q1, 0.75, q1)
    assert all(mid[k] == pytest.approx(q1[k]) for k in q1)
    q2 = dict(q1, atm=0.10)
    ends = interpolate_tenor(0.25, 0.25, q1, 0.75, q2)
    assert ends["atm"] == pytest.approx(0.08)
    mid = interpolate_tenor(0.5, 0.25, q1, 0.75, q2)
    total = 0.5 * 0.08**2 * 0.25 + 0.5 * 0.10**2 * 0.75
    assert mid["atm"] == pytest.approx(np.sqrt(total / 0.5))
    with pytest.raises(AssertionError):
        interpolate_tenor(0.9, 0.25, q1, 0.75, q2)


def test_delta_vol_conversion_is_invertible() -> None:
    q = {"atm": 0.08, "rr25": -0.01, "bf25": 0.003, "rr10": -0.02, "bf10": 0.008}
    back = quotes_from_delta_vols(delta_point_vols(q))
    assert all(back[k] == pytest.approx(q[k]) for k in q)


def test_bracket_expiries() -> None:
    T = np.array([5 / 365, 20 / 365, 50 / 365, 120 / 365, 700 / 365])
    assert bracket_expiries(1 / 12, T, 10 / 365, 3.0) == (1, 2)
    assert bracket_expiries(0.25, T, 10 / 365, 3.0) == (2, 3)
    assert bracket_expiries(1.0, T, 10 / 365, 3.0) is None
    assert bracket_expiries(1.0, T, 10 / 365, 10.0) == (3, 4)


@pytest.mark.market_data
def test_load_fx_smiles_one_etf_one_month() -> None:
    smiles, meta = load_fx_smiles(["EURUSD"], ["1M"], "2023-05-01", "2023-05-31", freq="weekly")
    assert isinstance(smiles, pd.DataFrame) and "coverage" in meta
    assert {"atm", "rr25", "bf25", "rr10", "bf10", "F", "T", "spot", "n_strikes_used"} <= set(smiles.columns)
    if len(smiles):
        assert smiles["atm"].between(0.02, 0.30).all()
