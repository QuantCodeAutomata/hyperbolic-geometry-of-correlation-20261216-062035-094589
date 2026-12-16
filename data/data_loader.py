"""OHLCV bars from the QuantX Dataloader REST API, one tidy table per load."""

import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from src.fx_options import TENOR_YEARS, expiry_smiles, tenor_quotes

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15  # tickers per request; batches are split by ticker, never by date
MAX_PARALLEL = 4  # concurrent requests
RETRY_STATUSES = {429, 503, 504}
CACHE_DIR = Path("/tmp/hgc_data_cache")  # outside the repository, never committed


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


def _headers() -> dict[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return {
        "Authorization": f"Bearer {dataloader_key}",
        "X-Massive-Api-Key": massive_key,
    }


def _request(method: str, route: str, body: dict | None = None) -> dict:
    headers = _headers()
    if route != "/fetch-ohlcvs":
        del headers["X-Massive-Api-Key"]  # the Massive key goes to fetch-ohlcvs only
    for attempt in range(3):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        response = requests.request(
            method, API_ROOT + route, json=body, headers=headers, timeout=900
        )
        if response.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
            f"{error.get('error', '')} {error.get('details', '')}"
        )
    return response.json()


def _bars_of(answer: dict, request: dict, batch: int) -> pd.DataFrame:
    """The wide table of one answer: inline rows, or one CSV export when stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": f"batch{batch}",  # a file label: the export holds every ticker
        "dataset_name": "ohlcv",
        "timeframe": request["timeframe"],
        "start_date": request["start_date"],
        "end_date": request["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    # A signed link: plain GET without credentials; never log or store it.
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    """Wide columns (one ticker: open..; several: AAPL_open..; stored CSV export:
    aapl_open.. by alias) to rows of timestamp, date, ticker, open..volume."""
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in FIELDS:
            for name in (f"{ticker}_{field}", f"{alias}_{field}", field):
                if name in wide.columns:
                    columns[name] = field
                    break
            else:
                raise DataloaderError(f"{ticker}: no {field} column in the answer")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))  # an absent bar is not a zero bar
    bars = pd.concat(frames, ignore_index=True)
    # Daily bars are stamped at midnight New York time, stored in UTC.
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars.insert(1, "date", local.dt.normalize().dt.tz_localize(None))
    return bars.sort_values(["ticker", "timestamp"], ignore_index=True)


def _load_batch(request: dict, batch: int) -> tuple[pd.DataFrame, list[dict], dict]:
    answer = _request("POST", "/fetch-ohlcvs", request)
    details = answer["result"].get("ticker_details") or []
    loaded = [d for d in details if not d.get("error")]
    wide = _bars_of(answer, request, batch) if loaded else pd.DataFrame()
    bars = _tidy(wide, details) if loaded else pd.DataFrame()
    notes = {
        "result_id": answer["result"].get("result_id") or answer.get("result_id"),
        "meta": answer.get("meta"),
        "normalization_warnings": answer.get("normalization_warnings"),
    }
    return bars, details, notes


def load_ohlcv(
    tickers: list[str],
    start_date: str,
    end_date: str,
    timeframe: str = "1d",
    *,
    adjust_dividends: bool = True,
    identity_date: str | None = None,
    yahoo_backstop: bool = True,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Bars for ``tickers`` over the full inclusive window, and load metadata.

    Returns rows of timestamp (UTC), date, ticker, open, high, low, close,
    volume, sorted by ticker and time, plus metadata with every ticker's
    ``ticker_details`` entry. Tickers that failed are listed under ``failed``;
    the load fails only when no ticker loads.
    """
    request = {
        "timeframe": timeframe,
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": adjust_dividends,
        "yahoo_backstop": yahoo_backstop,
    }
    if identity_date:
        request["identity_date"] = identity_date
    tickers = list(dict.fromkeys(tickers))
    key = hashlib.sha256(
        json.dumps({**request, "tickers": sorted(tickers)}, sort_keys=True).encode()
    ).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv.gz", CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        bars = pd.read_csv(bars_path, parse_dates=["timestamp", "date"])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        return bars, json.loads(meta_path.read_text())

    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        results = list(pool.map(
            lambda item: _load_batch({**request, "tickers": item[1]}, item[0]),
            enumerate(batches),
        ))
    frames = [bars for bars, _, _ in results if not bars.empty]
    details = [detail for _, batch_details, _ in results for detail in batch_details]
    failed = {d["ticker"]: d["error"].get("message") for d in details if d.get("error")}
    if not frames:
        raise DataloaderError(f"No ticker loaded: {failed}")
    bars = pd.concat(frames, ignore_index=True)
    meta = {
        "request": request,
        "ticker_details": details,
        "failed": failed,
        "warnings": {d["ticker"]: d["warnings"] for d in details if d.get("warnings")},
        "non_massive_source": {
            d["ticker"]: d["data_source"]
            for d in details
            if d.get("data_source") not in (None, "massive")
        },
        "batches": [notes for _, _, notes in results],
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


# ---------------------------------------------------------------------------
# FX-ETF option bars (Massive REST) -> raw caches for the reconstructed FX smiles
# ---------------------------------------------------------------------------

MASSIVE_ROOT = "https://api.massive.com"
FX_CACHE_DIR = Path("/tmp/fx_cache")  # raw option bars, outside the repository, never committed
FX_ETF = {  # pair -> (ETF, True if the ETF is quoted as USD per foreign unit, i.e. the pair is FOR/USD)
    "EURUSD": ("FXE", True),
    "USDJPY": ("FXY", False),
    "GBPUSD": ("FXB", True),
    "AUDUSD": ("FXA", True),
    "USDCHF": ("FXF", False),
    "USDCAD": ("FXC", False),
}
OPTION_BARS_START = "2014-06-02"  # first date of option trade history in the Massive plan
OPTION_LOOKBACK_DAYS = 800  # bars requested per contract: expiry - 800 days .. expiry (covers LEAPS)
OPTION_STRIKE_BAND = 0.25  # contracts with a strike outside [min spot*(1-b), max spot*(1+b)] over their life are skipped
OPTION_BAR_COLUMNS = ("ticker", "date", "open", "high", "low", "close", "volume", "n", "vw")


def _massive_get(url: str, params: dict | None = None) -> dict:
    """GET on the Massive REST API with the bearer key and retries on throttling / server errors."""
    load_dotenv()
    headers = {"Authorization": f"Bearer {os.environ['MASSIVE_API_KEY']}"}
    for attempt in range(5):
        response = requests.get(url, params=params, headers=headers, timeout=120)
        if response.status_code not in RETRY_STATUSES or attempt == 4:
            break
        time.sleep(float(response.headers.get("Retry-After") or 2 * 2**attempt))
    if response.status_code != 200:
        raise DataloaderError(f"{url}: HTTP {response.status_code} {response.text[:200]}")
    return response.json()


def list_option_contracts(underlying: str, use_cache: bool = True) -> pd.DataFrame:
    """All listed (expired and live) standard contracts of ``underlying``: ticker, type, strike, expiry.

    Source: Massive ``/v3/reference/options/contracts`` (expired=true plus live). Adjusted contracts (non-standard
    root after a special distribution) are dropped. Cached in /tmp/fx_cache/contracts_<underlying>.csv.gz.
    """
    path = FX_CACHE_DIR / f"contracts_{underlying}.csv.gz"
    if use_cache and path.exists():
        return pd.read_csv(path, parse_dates=["expiration_date"])
    rows = []
    for expired in ("true", "false"):
        url, params = MASSIVE_ROOT + "/v3/reference/options/contracts", {
            "underlying_ticker": underlying, "expired": expired, "limit": 1000,
            "sort": "expiration_date", "order": "asc"}
        while url:
            page = _massive_get(url, params)
            rows += page.get("results", [])
            url, params = page.get("next_url"), None
    contracts = pd.DataFrame(rows).drop_duplicates("ticker")
    contracts = contracts[contracts["ticker"].str.startswith(f"O:{underlying}") & (contracts["shares_per_contract"] == 100)]
    contracts = contracts[["ticker", "contract_type", "strike_price", "expiration_date", "exercise_style"]]
    FX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    contracts.to_csv(path, index=False)
    return contracts.assign(expiration_date=pd.to_datetime(contracts["expiration_date"]))


def _contract_bars(ticker: str, first: str, last: str) -> pd.DataFrame:
    """Daily bars of one option contract (empty if it never traded in the window)."""
    answer = _massive_get(
        f"{MASSIVE_ROOT}/v2/aggs/ticker/{ticker}/range/1/day/{first}/{last}",
        {"limit": 50000, "sort": "asc", "adjusted": "false"},
    )
    rows = answer.get("results") or []
    bars = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "n", "vw"])
    stamps = pd.to_datetime(bars["t"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    bars.insert(0, "date", stamps.dt.normalize().dt.tz_localize(None).dt.strftime("%Y-%m-%d"))
    bars.insert(0, "ticker", ticker)
    bars = bars.drop(columns="t").rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    return bars[list(OPTION_BAR_COLUMNS)]


def _contracts_to_download(underlying: str, spot: pd.Series, start_date: str, end_date: str) -> pd.DataFrame:
    """Contracts alive in [start_date, end_date] (+ the 800-day horizon of the longest tenor) whose strike is within
    the band around the ETF price range over the bar window."""
    contracts = list_option_contracts(underlying)
    horizon = pd.Timestamp(end_date) + pd.Timedelta(days=OPTION_LOOKBACK_DAYS)
    contracts = contracts[
        (contracts["expiration_date"] >= max(pd.Timestamp(start_date), pd.Timestamp(OPTION_BARS_START)))
        & (contracts["expiration_date"] <= horizon)].copy()
    first = (contracts["expiration_date"] - pd.Timedelta(days=OPTION_LOOKBACK_DAYS)).clip(lower=pd.Timestamp(OPTION_BARS_START))
    lows, highs = [], []
    for start, end in zip(first, contracts["expiration_date"]):
        window = spot.loc[start:end]
        lows.append(window.min() if len(window) else float("nan"))
        highs.append(window.max() if len(window) else float("nan"))
    contracts["first"], contracts["spot_lo"], contracts["spot_hi"] = first, lows, highs
    ok = (contracts["strike_price"] >= contracts["spot_lo"] * (1 - OPTION_STRIKE_BAND)) & (
        contracts["strike_price"] <= contracts["spot_hi"] * (1 + OPTION_STRIKE_BAND))
    return contracts[ok].sort_values(["expiration_date", "strike_price"], ignore_index=True)


def download_option_bars(
    underlyings: list[str], end_date: str, start_date: str = OPTION_BARS_START, log: bool = True
) -> dict[str, int]:
    """Download (resumable) daily bars of all FX-ETF option contracts into /tmp/fx_cache/bars_<underlying>.csv.

    One Massive aggregates request per contract, MAX_PARALLEL requests in flight; ``done_<underlying>.txt`` lists the
    contracts already requested (also those without any trade), so an interrupted run continues where it stopped.
    Returns the number of contracts requested per underlying in this call.
    """
    FX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    closes, _ = load_ohlcv(underlyings, "2014-01-01", end_date, adjust_dividends=False)
    requested = {}
    for underlying in underlyings:
        spot = closes[closes["ticker"] == underlying].set_index("date")["close"]
        todo = _contracts_to_download(underlying, spot, start_date, end_date)
        bars_path, done_path = FX_CACHE_DIR / f"bars_{underlying}.csv", FX_CACHE_DIR / f"done_{underlying}.txt"
        done = set(done_path.read_text().split()) if done_path.exists() else set()
        todo = todo[~todo["ticker"].isin(done)]
        if not bars_path.exists():
            bars_path.write_text(",".join(OPTION_BAR_COLUMNS) + "\n")
        requested[underlying] = len(todo)
        started = time.time()

        def fetch(row: pd.Series) -> pd.DataFrame:
            return _contract_bars(row["ticker"], row["first"].strftime("%Y-%m-%d"), row["expiration_date"].strftime("%Y-%m-%d"))

        with ThreadPoolExecutor(MAX_PARALLEL) as pool, open(bars_path, "a") as bars_file, open(done_path, "a") as done_file:
            rows = [row for _, row in todo.iterrows()]
            for i, bars in enumerate(pool.map(fetch, rows, chunksize=1)):
                bars.to_csv(bars_file, header=False, index=False)
                done_file.write(rows[i]["ticker"] + "\n")
                if log and i % 2000 == 0:
                    print(f"{underlying} {i}/{len(todo)} {time.time() - started:.0f}s", flush=True)
                if i % 200 == 0:
                    bars_file.flush()
                    done_file.flush()
    return requested


FX_SMILE_COLUMNS = [
    "date", "pair", "tenor", "atm", "rr25", "bf25", "rr10", "bf10", "F", "T", "spot", "etf_spot",
    "n_strikes_used", "fit_rms", "tick_vol", "tol_proxy", "T_lower", "T_upper",
]


def _option_chain(underlying: str) -> pd.DataFrame:
    """Cached daily option bars of one ETF joined with the contract terms (columns of an option chain)."""
    bars = pd.read_csv(FX_CACHE_DIR / f"bars_{underlying}.csv", parse_dates=["date"]).drop_duplicates(["ticker", "date"])
    terms = list_option_contracts(underlying).rename(columns={"strike_price": "strike", "expiration_date": "expiry"})
    chain = bars.merge(terms[["ticker", "contract_type", "strike", "expiry"]], on="ticker", how="inner")
    chain["is_call"] = chain["contract_type"] == "call"
    return chain[["date", "expiry", "strike", "is_call", "close", "volume"]]


def _sample_dates(trading_days: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Last trading day of every calendar month / ISO week, or every trading day."""
    if freq == "daily":
        return trading_days
    assert freq in ("weekly", "monthly"), freq
    period = trading_days.to_period("W" if freq == "weekly" else "M")
    return trading_days.to_series().groupby(period).max().to_numpy()  # type: ignore[return-value]


def _fx_smiles_of_pair(
    pair: str, tenors: list[str], dates: pd.DatetimeIndex, etf_close: pd.Series, fx_close: pd.Series,
    chain: pd.DataFrame, forward: str,
) -> list[dict]:
    """Rows (one per date and tenor) of the pair's smiles on the sample dates."""
    invert = not FX_ETF[pair][1]
    by_date = {d: g for d, g in chain[chain["date"].isin(dates)].groupby("date")}
    rows = []
    for date in dates:
        if date not in by_date or date not in etf_close.index:
            continue
        etf_spot = float(etf_close[date])
        smiles = expiry_smiles(by_date[date].drop(columns="date"), etf_spot, date, forward)
        for tenor in tenors:
            q = tenor_quotes(smiles, TENOR_YEARS[tenor], invert)
            if q is None:
                continue
            fx_spot = float(fx_close.get(date, float("nan")))
            ratio = q["F_etf"] / etf_spot
            ratio = 1.0 / ratio if invert else ratio
            rows.append({
                "date": date, "pair": pair, "tenor": tenor, **{k: q[k] for k in ("atm", "rr25", "bf25", "rr10", "bf10")},
                "F": fx_spot * ratio, "T": TENOR_YEARS[tenor], "spot": fx_spot, "etf_spot": etf_spot,
                "n_strikes_used": q["n_strikes_used"], "fit_rms": q["fit_rms"], "tick_vol": q["tick_vol"],
                "tol_proxy": max(q["fit_rms"], q["tick_vol"]), "T_lower": q["T_lower"], "T_upper": q["T_upper"],
            })
    return rows


def load_fx_smiles(
    pairs: list[str],
    tenors: list[str],
    start_date: str,
    end_date: str,
    freq: str = "monthly",
    *,
    forward: str = "auto",
    download: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Daily smiles of FX-ETF options in the five-point form, one row per (date, pair, tenor).

    Reconstructs ATM, 25d/10d risk reversal and butterfly (decimal vol units) of FXE/FXY/FXB/FXA/FXF/FXC options
    (EURUSD, USDJPY, GBPUSD, AUDUSD, USDCHF, USDCAD) from Massive daily option bars, at the constant tenors ``tenors``
    ("1M", "3M", "1Y"), on the last trading day of every month / week (``freq``) or every trading day. Pairs
    quoted as USD/foreign (USDJPY, USDCHF, USDCAD) are the reciprocal of the ETF, so their risk reversals are the
    ETF's with the opposite sign. ``spot`` is the FX daily close (``C:<pair>``, a UTC-day bar ending at 19:00-20:00 New York time, i.e. 3-4 hours after the ETF close), ``F`` = spot * the ETF forward/ETF
    close ratio (oriented as the pair), ``etf_spot`` the unadjusted ETF close, ``T`` the constant tenor in years.
    Bars carry no bid/ask: ``tol_proxy`` = max(fit_rms, tick_vol) (vol units) is a noise proxy, where ``fit_rms`` is
    the RMS of the smile-fit residuals and ``tick_vol`` the vol-equivalent of half a 0.05 price tick at the ATM strike.

    Raw bars are cached in /tmp/fx_cache; missing contracts are downloaded when ``download`` is set. ``meta`` holds
    ``coverage`` (per pair/tenor: first/last date, rows, sample dates) and the processing settings.
    """
    key = hashlib.sha256(json.dumps([sorted(pairs), sorted(tenors), start_date, end_date, freq, forward]).encode()).hexdigest()[:16]
    cache_path = FX_CACHE_DIR / f"smiles_{key}.pkl"
    if cache_path.exists() and not download:
        return pd.read_pickle(cache_path)
    start = max(pd.Timestamp(start_date), pd.Timestamp(OPTION_BARS_START))
    etfs = [FX_ETF[p][0] for p in pairs]
    if download or any(not (FX_CACHE_DIR / f"bars_{e}.csv").exists() for e in etfs):
        download_option_bars(etfs, end_date, start.strftime("%Y-%m-%d"), log=False)
    closes, _ = load_ohlcv(etfs, "2014-01-01", end_date, adjust_dividends=False)
    fx = pd.concat([load_ohlcv([f"C:{p}"], "2014-01-01", end_date)[0] for p in pairs], ignore_index=True)
    rows = []
    for pair in pairs:
        etf = FX_ETF[pair][0]
        etf_close = closes[closes["ticker"] == etf].set_index("date")["close"]
        pair_bars = fx[fx["ticker"] == f"C:{pair}"]
        fx_close = pd.Series(pair_bars["close"].to_numpy(), index=pair_bars["timestamp"].dt.tz_localize(None))
        days = etf_close.index[(etf_close.index >= start) & (etf_close.index <= pd.Timestamp(end_date))]
        dates = pd.DatetimeIndex(_sample_dates(days, freq))
        chain = _option_chain(etf)
        rows += _fx_smiles_of_pair(pair, tenors, dates, etf_close, fx_close, chain, forward)
    smiles = pd.DataFrame(rows, columns=FX_SMILE_COLUMNS)
    smiles = smiles.sort_values(["pair", "tenor", "date"], ignore_index=True)
    coverage = smiles.groupby(["pair", "tenor"]).agg(
        first_date=("date", "min"), last_date=("date", "max"), n_rows=("date", "size")).reset_index()
    meta = {
        "coverage": coverage, "freq": freq, "forward": forward, "sources": {
            "option bars": "Massive REST /v2/aggs (daily, adjusted=false), contracts /v3/reference/options/contracts",
            "ETF close": "load_ohlcv(adjust_dividends=False)", "FX spot": "load_ohlcv('C:<pair>')"},
        "cache_dir": str(FX_CACHE_DIR), "etf": {p: FX_ETF[p][0] for p in pairs},
    }
    pd.to_pickle((smiles, meta), cache_path)
    return smiles, meta
