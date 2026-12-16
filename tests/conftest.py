"""Shared pytest configuration."""

import os

import pandas as pd
import pytest

from data.data_loader import load_ohlcv
from src.cov_averaging import returns_from_ohlcv


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: needs live market data (skipped without API keys)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY"):
        return
    skip = pytest.mark.skip(reason="DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    for item in items:
        if "market_data" in item.keywords:
            item.add_marker(skip)


ETF_SLICE_TICKERS = ["SPY", "TLT", "GLD", "EFA"]


@pytest.fixture(scope="session")
def etf_returns_slice(request: pytest.FixtureRequest) -> pd.DataFrame:
    """Daily log returns of 4 ETFs over about two years, loaded through data.data_loader and cached in the pytest cache."""
    path = request.config.cache.mkdir("etf_slice") / "returns.pkl"
    if path.exists():
        return pd.read_pickle(path)
    bars, _ = load_ohlcv(ETF_SLICE_TICKERS, "2022-01-03", "2024-01-05")
    returns = returns_from_ohlcv(bars)[ETF_SLICE_TICKERS]
    returns.to_pickle(path)
    return returns
