"""
Section 15: Fair Value Gap detection (3-candle model).

Bullish FVG: Candle 1 High < Candle 3 Low (an imbalance left behind by a
displacement move through candle 2). Only fully formed 3-candle patterns
are ever considered -- a gap is only knowable once candle 3 has closed, so
`confirmed_at == candle_3_time`, never candle 2's time.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.strategy import indicators


@dataclass
class FVG:
    timeframe: str
    high: float          # top of the gap (candle 3 low)
    low: float            # bottom of the gap (candle 1 high)
    midpoint: float
    size: float
    atr_normalized_size: float
    created_at: pd.Timestamp    # candle 3 close time (when the gap became knowable)
    candle1_time: pd.Timestamp
    tap_time: pd.Timestamp | None = None
    filled: bool = False
    filled_at: pd.Timestamp | None = None

    def entry_price(self, mode: str = None) -> float:
        mode = mode or config.FVG_ENTRY_MODE
        if mode == "50_PERCENT":
            return self.midpoint
        if mode == "BELOW_50_PERCENT":
            return self.low + (self.midpoint - self.low) * 0.5
        if mode == "FULL_ZONE":
            return self.low
        raise ValueError(f"Unknown FVG_ENTRY_MODE: {mode}")


def detect_bullish_fvgs(df: pd.DataFrame, timeframe: str) -> list[FVG]:
    if len(df) < 3:
        return []

    atr_series = indicators.atr(df)
    highs = df["high"].values
    lows = df["low"].values
    times = df.index

    fvgs = []
    for i in range(2, len(df)):
        c1_high = highs[i - 2]
        c3_low = lows[i]
        if c1_high < c3_low:
            size = c3_low - c1_high
            atr_val = atr_series.iloc[i]
            fvgs.append(
                FVG(
                    timeframe=timeframe,
                    high=float(c3_low),
                    low=float(c1_high),
                    midpoint=float((c1_high + c3_low) / 2),
                    size=float(size),
                    atr_normalized_size=float(size / atr_val) if pd.notna(atr_val) and atr_val else float("nan"),
                    created_at=times[i],
                    candle1_time=times[i - 2],
                )
            )
    return fvgs


def mark_fvg_taps_and_fills(fvgs: list[FVG], df: pd.DataFrame) -> None:
    """Mutates each FVG: records the first time price re-enters the gap
    (tap) and whether the gap was later fully filled (price traded through
    the low of the gap), using only bars strictly after `created_at`."""
    lows = df["low"].to_numpy()
    for gap in fvgs:
        start = df.index.searchsorted(gap.created_at, side="right")
        touched = lows[start:] <= gap.high
        if touched.any():
            gap.tap_time = df.index[start + int(touched.argmax())]
        filled = lows[start:] <= gap.low
        if filled.any():
            gap.filled = True
            gap.filled_at = df.index[start + int(filled.argmax())]


def unfilled_fvgs_confirmed_by(fvgs: list[FVG], as_of: pd.Timestamp) -> list[FVG]:
    return [g for g in fvgs if g.created_at <= as_of and not g.filled]
