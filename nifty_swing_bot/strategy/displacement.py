"""
Section 13: Objective bullish displacement rules.

A candle is "displacement" if its body is unusually large relative to
recent average body size AND/OR ATR, and it closes strongly in its own
favour (close near the high for bullish displacement). All thresholds are
configurable (config.py) rather than hard-coded here.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.strategy import indicators


@dataclass
class DisplacementEvent:
    timeframe: str
    index: int
    bar_time: pd.Timestamp
    body_size: float
    atr: float
    body_atr_ratio: float
    volume: float
    close_location: float
    consecutive_count: int
    direction: str  # "bullish" | "bearish"


def compute_displacement_flags(
    df: pd.DataFrame,
    body_vs_avg_body: float = None,
    body_vs_atr: float = None,
    min_close_location: float = None,
    lookback: int = None,
) -> pd.DataFrame:
    """Return df augmented with displacement diagnostic columns + a boolean 'is_displacement'."""
    body_vs_avg_body = body_vs_avg_body if body_vs_avg_body is not None else config.DISPLACEMENT_BODY_VS_AVG_BODY
    body_vs_atr = body_vs_atr if body_vs_atr is not None else config.DISPLACEMENT_BODY_VS_ATR
    min_close_location = (
        min_close_location if min_close_location is not None else config.DISPLACEMENT_MIN_CLOSE_LOCATION
    )
    lookback = lookback if lookback is not None else config.DISPLACEMENT_LOOKBACK

    out = df.copy()
    out["body_size"] = indicators.body_size(df)
    out["atr"] = indicators.atr(df)
    out["avg_body"] = indicators.average_body(df, lookback)
    out["close_loc"] = indicators.close_location(df)
    out["direction"] = pd.Series(
        ["bullish" if c >= o else "bearish" for c, o in zip(df["close"], df["open"])],
        index=df.index,
    )

    size_ok = (out["body_size"] >= out["avg_body"] * body_vs_avg_body) | (
        out["body_size"] >= out["atr"] * body_vs_atr
    )
    close_ok = out["close_loc"] >= min_close_location
    out["is_displacement"] = size_ok.fillna(False) & close_ok.fillna(False) & (out["direction"] == "bullish")
    return out


def find_bullish_displacement_after(
    df: pd.DataFrame,
    timeframe: str,
    after_time: pd.Timestamp,
    max_bars_ahead: int = 10,
) -> DisplacementEvent | None:
    """
    First bullish displacement candle strictly after `after_time`, searching
    at most `max_bars_ahead` bars forward. Used to confirm an SSL sweep was
    followed by real displacement (Section 7/9), never by scanning into
    bars that would not yet exist at `after_time` in live trading -- the
    caller is expected to only invoke this once those future bars are
    already part of the historical replay being evaluated.
    """
    flagged = compute_displacement_flags(df)
    window = flagged[flagged.index > after_time].iloc[:max_bars_ahead]
    hits = window[window["is_displacement"]]
    if hits.empty:
        return None

    row = hits.iloc[0]
    idx = df.index.get_loc(hits.index[0])
    consecutive = 1
    j = idx - 1
    while j >= 0 and flagged["is_displacement"].iloc[j]:
        consecutive += 1
        j -= 1

    return DisplacementEvent(
        timeframe=timeframe,
        index=idx,
        bar_time=hits.index[0],
        body_size=float(row["body_size"]),
        atr=float(row["atr"]) if pd.notna(row["atr"]) else float("nan"),
        body_atr_ratio=float(row["body_size"] / row["atr"]) if pd.notna(row["atr"]) and row["atr"] else float("nan"),
        volume=float(row["volume"]),
        close_location=float(row["close_loc"]),
        consecutive_count=consecutive,
        direction=row["direction"],
    )
