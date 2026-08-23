"""
Section 2A: EOD data (Monthly / Weekly / Daily) via jugaad-data (NSE bhavcopy).

jugaad-data gives end-of-day OHLCV only, which is sufficient for 1D/1W/1M.
Weekly and Monthly bars are produced by resampling the *daily* series
upward (this is legitimate -- Section 2A only forbids faking 4H/1H
intraday bars by resampling daily data downward). Every fetch is cached to
CSV so the rest of the app can run offline against the last good pull.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.utils import get_logger

logger = get_logger(__name__)

WEEKLY_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
MONTHLY_AGG = WEEKLY_AGG


class DataUnavailableError(RuntimeError):
    """Raised when neither a live fetch nor a local cache is available."""


def _cache_path(symbol: str) -> Path:
    return config.DATA_DIR / f"{symbol}_daily.csv"


def _load_cache(symbol: str) -> pd.DataFrame | None:
    path = _cache_path(symbol)
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.index.tz is None:
        df.index = df.index.tz_localize(config.MARKET_TZ)
    return df


def _save_cache(symbol: str, df: pd.DataFrame) -> None:
    df.to_csv(_cache_path(symbol))


def fetch_daily_eod(
    symbol: str,
    start: dt.date | None = None,
    end: dt.date | None = None,
    use_cache_on_failure: bool = True,
) -> pd.DataFrame:
    """
    Fetch daily EOD OHLCV for `symbol` from NSE via jugaad-data.

    Returns a DataFrame indexed by tz-aware timestamp (Asia/Kolkata) with
    columns open/high/low/close/volume. On network/library failure, falls
    back to the local cache (if any) and logs clearly that cached data is
    being used, rather than pretending the fetch succeeded.
    """
    end = end or dt.date.today()
    start = start or (end - dt.timedelta(days=365 * config.BACKTEST_YEARS_MAX))

    try:
        from jugaad_data.nse import stock_df

        raw = stock_df(symbol=symbol, from_date=start, to_date=end, series="EQ")
        if raw is None or raw.empty:
            raise DataUnavailableError(f"jugaad-data returned no rows for {symbol}")

        raw = raw.rename(
            columns={
                "DATE": "date",
                "OPEN": "open",
                "HIGH": "high",
                "LOW": "low",
                "CLOSE": "close",
                "VOLUME": "volume",
            }
        )
        raw["date"] = pd.to_datetime(raw["date"])
        df = raw.set_index("date")[["open", "high", "low", "close", "volume"]].sort_index()
        df.index = df.index.tz_localize(config.MARKET_TZ)
        _save_cache(symbol, df)
        logger.info("Fetched %d daily EOD rows for %s via jugaad-data", len(df), symbol)
        return df

    except Exception as exc:  # noqa: BLE001 - any failure falls back to cache
        logger.warning("Live EOD fetch failed for %s (%s).", symbol, exc)
        if not use_cache_on_failure:
            raise DataUnavailableError(str(exc)) from exc
        cached = _load_cache(symbol)
        if cached is None or cached.empty:
            raise DataUnavailableError(
                f"No live data and no cache available for {symbol}: {exc}"
            ) from exc
        logger.warning("Falling back to cached daily data for %s (%d rows).", symbol, len(cached))
        return cached


def resample_to_weekly(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily EOD candles to weekly (week ending Friday, NSE convention)."""
    if daily_df.empty:
        return daily_df
    return daily_df.resample("W-FRI").agg(WEEKLY_AGG).dropna(how="any")


def resample_to_monthly(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily EOD candles to calendar-month bars."""
    if daily_df.empty:
        return daily_df
    return daily_df.resample("ME").agg(MONTHLY_AGG).dropna(how="any")


def get_multi_timeframe_eod(
    symbol: str, start: dt.date | None = None, end: dt.date | None = None
) -> dict[str, pd.DataFrame]:
    """Return {'1D': df, '1W': df, '1M': df} for a symbol, all no-lookahead safe."""
    daily = fetch_daily_eod(symbol, start=start, end=end)
    return {
        "1D": daily,
        "1W": resample_to_weekly(daily),
        "1M": resample_to_monthly(daily),
    }
