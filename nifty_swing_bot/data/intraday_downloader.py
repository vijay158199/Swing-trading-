"""
Section 2A: Intraday data (4H / 1H) feasibility.

jugaad-data (EOD bhavcopy) does NOT provide intraday candles. This module
implements Option A from Section 2A: pull multi-month 1-minute history via
OpenChart (marketcalls/openchart) and resample it locally into 4H/1H bars,
anchored to the real NSE session (09:15-15:30 IST) rather than to
wall-clock midnight.

If OpenChart is unavailable and no broker API key is configured
(INTRADAY_DATA_SOURCE == "unavailable"), 4H/1H stages are skipped entirely
and reported as such -- this module NEVER substitutes daily data resampled
into fake "4H/1H" bars (that is explicitly forbidden by Section 2A/47).

Session bucketing
------------------
The NSE cash session is 09:15-15:30 IST = 375 minutes, which does not
divide evenly into 4-hour blocks. The bins used here are:

  1H bins (6 per day + 1 short bin):
    09:15-10:15, 10:15-11:15, 11:15-12:15, 12:15-13:15,
    13:15-14:15, 14:15-15:15, 15:15-15:30 (15-min residual bin)

  4H bins (2 per day, both irregular by design):
    09:15-13:15 (4h00m), 13:15-15:30 (2h15m residual bin)

These boundaries are fixed and documented here rather than left to
pandas' default midnight-anchored resampling, which would silently produce
misaligned/meaningless bars for an exchange session that doesn't start at
00:00.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.utils import get_logger

logger = get_logger(__name__)

SESSION_OPEN = dt.time(9, 15)
SESSION_CLOSE = dt.time(15, 30)

TIMEFRAME_MINUTES = {"1H": 60, "4H": 240}


class IntradayUnavailableError(RuntimeError):
    """Raised when no genuine intraday history can be sourced for a symbol."""


def _cache_path(symbol: str) -> Path:
    return config.DATA_DIR / f"{symbol}_1min.csv"


def _session_bin_edges(day: pd.Timestamp, minutes: int) -> list[pd.Timestamp]:
    """Bin start edges for one trading day, anchored at 09:15 (see module docstring)."""
    tz = day.tz
    start = pd.Timestamp.combine(day.date(), SESSION_OPEN).tz_localize(tz)
    close = pd.Timestamp.combine(day.date(), SESSION_CLOSE).tz_localize(tz)
    edges = []
    cursor = start
    while cursor < close:
        edges.append(cursor)
        cursor += pd.Timedelta(minutes=minutes)
    return edges


def resample_intraday(one_min_df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample 1-minute bars to '1H' or '4H', anchored to the NSE session open."""
    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported intraday timeframe: {timeframe}")
    if one_min_df.empty:
        return one_min_df

    minutes = TIMEFRAME_MINUTES[timeframe]
    df = one_min_df.sort_index()
    df["_day"] = df.index.floor("D")

    labels = []
    for day, day_df in df.groupby("_day"):
        edges = _session_bin_edges(day, minutes)
        if not edges:
            continue
        # Use DatetimeIndex.searchsorted (not a manual int64/.value comparison):
        # a DatetimeIndex's native storage resolution (ns/us/etc, which varies
        # by pandas version) does not necessarily match Timestamp.value's
        # fixed nanosecond unit, so comparing raw ints directly can silently
        # misalign every bar into the wrong bin.
        idx_positions = pd.DatetimeIndex(edges).searchsorted(day_df.index, side="right") - 1
        idx_positions = np.clip(idx_positions, 0, len(edges) - 1)
        labels.extend(edges[i] for i in idx_positions)

    df = df.drop(columns="_day")
    df["_bin"] = labels
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    out = df.groupby("_bin").agg(agg)
    out.index.name = "timestamp"
    return out.sort_index()


def fetch_intraday_1min(
    symbol: str,
    start: dt.date | None = None,
    end: dt.date | None = None,
) -> pd.DataFrame:
    """
    Fetch 1-minute OHLCV via OpenChart when INTRADAY_DATA_SOURCE == "openchart".

    Raises IntradayUnavailableError (never fabricates data) if the source is
    "unavailable" or the fetch fails and no cache exists.
    """
    if config.INTRADAY_DATA_SOURCE == "unavailable":
        raise IntradayUnavailableError(
            "INTRADAY_DATA_SOURCE is 'unavailable'. Configure OpenChart or a "
            "broker API (Section 2A) to enable 4H/1H analysis; Monthly/Weekly/"
            "Daily analysis still works via EOD data."
        )

    end = end or dt.date.today()
    start = start or (end - dt.timedelta(days=180))

    try:
        if config.INTRADAY_DATA_SOURCE == "openchart":
            from openchart import NSEData

            # NSEData needs no separate download/login step; `historical()`
            # handles session cookies internally. `segment='EQ'` selects
            # cash-market equities (not 'exchange=' -- that kwarg doesn't
            # exist on this API).
            nse = NSEData()
            raw = nse.historical(
                symbol=symbol,
                segment="EQ",
                start=dt.datetime.combine(start, SESSION_OPEN),
                end=dt.datetime.combine(end, SESSION_CLOSE),
                interval="1m",
            )
            if raw is None or len(raw) == 0:
                raise IntradayUnavailableError(f"OpenChart returned no 1-min rows for {symbol}")

            raw = raw.rename(columns={c: c.lower() for c in raw.columns})
            if "timestamp" in raw.columns:
                # some OpenChart versions return the timestamp as a column
                raw["timestamp"] = pd.to_datetime(raw["timestamp"])
                df = raw.set_index("timestamp")[["open", "high", "low", "close", "volume"]].sort_index()
            else:
                # installed version (0.2.0) already returns a DatetimeIndex
                # named "Timestamp" -- use it directly rather than hunting
                # for a timestamp column among the price columns.
                df = raw[["open", "high", "low", "close", "volume"]].sort_index()
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index)

            # NOTE: OpenChart 0.2.0's process_historical_data() converts the
            # API's epoch-ms timestamps via `utc=True` and then *strips* the
            # tz info without converting to IST first -- so whether the
            # resulting naive value is already local IST wall-clock or is
            # actually still UTC wall-clock depends on what the upstream API
            # encoded. We assume it's already IST (the common convention for
            # Indian market data feeds) and localize as such. VERIFY THIS
            # against a live fetch before trusting 4H/1H timestamps: the
            # first bar of a trading day should read ~09:15, not ~03:45 or
            # ~14:45. If it's off, convert from UTC instead of localizing:
            #   df.index = df.index.tz_localize("UTC").tz_convert(config.MARKET_TZ)
            if df.index.tz is None:
                df.index = df.index.tz_localize(config.MARKET_TZ)
            else:
                df.index = df.index.tz_convert(config.MARKET_TZ)

            df.to_csv(_cache_path(symbol))
            earliest = df.index.min().date().isoformat()
            config.INTRADAY_HISTORY_AVAILABLE_FROM = earliest
            logger.info(
                "Fetched %d 1-min rows for %s via OpenChart (from %s)",
                len(df), symbol, earliest,
            )
            return df

        elif config.INTRADAY_DATA_SOURCE == "broker_api":
            raise IntradayUnavailableError(
                "INTRADAY_DATA_SOURCE='broker_api' but no broker adapter is wired up. "
                "Implement the user's broker historical-data call here (Kite/Upstox/"
                "Angel One) using credentials from .env -- this project does not ship "
                "with broker credentials."
            )
        else:
            raise IntradayUnavailableError(
                f"Unknown INTRADAY_DATA_SOURCE={config.INTRADAY_DATA_SOURCE!r}"
            )

    except IntradayUnavailableError:
        raise
    except Exception as exc:  # noqa: BLE001
        cache_path = _cache_path(symbol)
        if cache_path.exists():
            logger.warning("Intraday fetch failed for %s (%s); using cache.", symbol, exc)
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            if df.index.tz is None:
                df.index = df.index.tz_localize(config.MARKET_TZ)
            return df
        raise IntradayUnavailableError(str(exc)) from exc


def get_multi_timeframe_intraday(
    symbol: str, start: dt.date | None = None, end: dt.date | None = None
) -> dict[str, pd.DataFrame]:
    """
    Return {'4H': df, '1H': df, 'source': str, 'available_from': str|None}.

    Callers (dashboard, backtest report) MUST surface `source` and
    `available_from` next to any 4H/1H results so a partial-history backtest
    is never misread as a full 3-5 year 4H/1H run (Section 2A).
    """
    result = {
        "4H": pd.DataFrame(),
        "1H": pd.DataFrame(),
        "source": config.INTRADAY_DATA_SOURCE,
        "available_from": config.INTRADAY_HISTORY_AVAILABLE_FROM,
    }
    try:
        one_min = fetch_intraday_1min(symbol, start=start, end=end)
    except IntradayUnavailableError as exc:
        logger.warning("4H/1H unavailable for %s: %s", symbol, exc)
        result["available_from"] = None
        return result

    result["4H"] = resample_intraday(one_min, "4H")
    result["1H"] = resample_intraday(one_min, "1H")
    result["available_from"] = one_min.index.min().date().isoformat()
    return result
