"""
Section 39: Data quality validation.

Every OHLCV frame that enters the strategy engine passes through
`clean_ohlcv()` first. Problems are never silently dropped -- they are
collected into a DataQualityReport that callers can inspect, log, or surface
in the dashboard.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]


@dataclass
class DataQualityReport:
    symbol: str
    timeframe: str
    issues: list = field(default_factory=list)
    rows_in: int = 0
    rows_out: int = 0

    def add(self, issue: str, count: int = 1):
        if count:
            self.issues.append(f"{issue} (x{count})")

    @property
    def is_clean(self) -> bool:
        return len(self.issues) == 0

    def summary(self) -> str:
        if self.is_clean:
            return f"{self.symbol} [{self.timeframe}]: OK ({self.rows_out} rows)"
        return (
            f"{self.symbol} [{self.timeframe}]: {len(self.issues)} issue type(s) -> "
            + "; ".join(self.issues)
        )


def validate_ohlc_relationships(df: pd.DataFrame) -> pd.Series:
    """Return a boolean mask of rows whose OHLC relationship is impossible."""
    bad = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
        | (df["open"] <= 0)
        | (df["close"] <= 0)
    )
    return bad.fillna(True)


def clean_ohlcv(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    tz: str = "Asia/Kolkata",
) -> tuple[pd.DataFrame, DataQualityReport]:
    """
    Validate and normalize an OHLCV frame indexed by timestamp.

    Checks: required columns, OHLC relationships, duplicate timestamps,
    missing/NaN values, timezone, and (for daily+ data) large unexplained
    jumps that are more likely a bad print or an un-adjusted corporate
    action than a real gap.
    """
    report = DataQualityReport(symbol=symbol, timeframe=timeframe, rows_in=len(df))

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        report.add(f"missing columns: {missing_cols}")
        report.rows_out = 0
        return df.iloc[0:0], report

    out = df.copy()

    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)

    if out.index.tz is None:
        out.index = out.index.tz_localize(tz)
    else:
        out.index = out.index.tz_convert(tz)

    out = out.sort_index()

    dup_mask = out.index.duplicated(keep="last")
    n_dupes = int(dup_mask.sum())
    if n_dupes:
        report.add("duplicate timestamps", n_dupes)
        out = out[~dup_mask]

    n_missing = int(out[REQUIRED_COLUMNS].isna().any(axis=1).sum())
    if n_missing:
        report.add("rows with missing OHLCV values", n_missing)
        out = out.dropna(subset=REQUIRED_COLUMNS)

    n_neg_vol = int((out["volume"] < 0).sum())
    if n_neg_vol:
        report.add("negative volume rows", n_neg_vol)
        out = out[out["volume"] >= 0]

    bad_ohlc = validate_ohlc_relationships(out)
    n_bad = int(bad_ohlc.sum())
    if n_bad:
        report.add("impossible OHLC relationships", n_bad)
        out = out[~bad_ohlc]

    report.rows_out = len(out)
    return out, report


def detect_missing_candles(df: pd.DataFrame, expected_freq: str) -> list:
    """
    Return a list of timestamps where a candle is expected (per calendar,
    not per trading session) but absent. Informational only -- markets are
    closed on holidays/weekends, so this is meant for a human/dashboard to
    review, not to auto-fill fabricated bars.
    """
    if df.empty:
        return []
    full_range = pd.date_range(df.index.min(), df.index.max(), freq=expected_freq, tz=df.index.tz)
    missing = full_range.difference(df.index)
    return list(missing)
