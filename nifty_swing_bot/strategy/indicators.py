"""
Small shared price/volume indicator helpers used across the strategy engine
(displacement, gaps, liquidity tolerance, stop-loss buffer, scoring, ...).
Kept in one place so every module computes ATR/body-size the same way.
"""

from __future__ import annotations

import pandas as pd


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's ATR. First `period` values are NaN (no lookahead: uses only
    completed bars up to and including the current one)."""
    tr = true_range(df)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def body_size(df: pd.DataFrame) -> pd.Series:
    return (df["close"] - df["open"]).abs()


def candle_range(df: pd.DataFrame) -> pd.Series:
    return df["high"] - df["low"]


def close_location(df: pd.DataFrame) -> pd.Series:
    """Where the close sits within the candle's range: 0 (at low) to 1 (at high)."""
    rng = candle_range(df).replace(0, pd.NA)
    loc = (df["close"] - df["low"]) / rng
    return loc.fillna(0.5)


def volume_sma(df: pd.DataFrame, period: int) -> pd.Series:
    return df["volume"].rolling(period, min_periods=period).mean()


def average_body(df: pd.DataFrame, period: int) -> pd.Series:
    return body_size(df).rolling(period, min_periods=period).mean()
