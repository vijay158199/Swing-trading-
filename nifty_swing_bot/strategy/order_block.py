"""
Section 16: Bullish Order Block detection.

Preferred definition (as specified): a bearish candle immediately preceding
strong bullish displacement that goes on to break structure, followed by a
later retracement back into that candle's range. Not every bearish candle
qualifies -- only the one that actually precedes a displacement leg counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nifty_swing_bot.strategy.displacement import DisplacementEvent
from nifty_swing_bot.strategy.structure import StructureEvent


@dataclass
class OrderBlock:
    timeframe: str
    high: float
    low: float
    time: pd.Timestamp        # the bearish OB candle itself
    created_at: pd.Timestamp   # == time; the OB is knowable once its own candle closes
    displacement_time: pd.Timestamp
    structure_break_time: pd.Timestamp | None
    mitigated: bool = False
    mitigated_at: pd.Timestamp | None = None

    def mid(self) -> float:
        return (self.high + self.low) / 2


def detect_bullish_order_blocks(
    df: pd.DataFrame,
    timeframe: str,
    displacement_events: list[DisplacementEvent],
    structure_events: list[StructureEvent] | None = None,
    max_lookback: int = 5,
) -> list[OrderBlock]:
    structure_events = structure_events or []
    order_blocks = []

    for disp in displacement_events:
        idx = disp.index
        ob_idx = None
        for j in range(idx - 1, max(idx - 1 - max_lookback, -1), -1):
            if df["close"].iloc[j] < df["open"].iloc[j]:
                ob_idx = j
                break
        if ob_idx is None:
            continue

        struct_break_time = None
        later_breaks = [ev.timestamp for ev in structure_events if ev.timestamp >= disp.bar_time]
        if later_breaks:
            struct_break_time = min(later_breaks)

        if struct_break_time is None:
            # Section 16: do NOT label a bearish candle as an OB without a
            # confirmed structure break following the displacement.
            continue

        order_blocks.append(
            OrderBlock(
                timeframe=timeframe,
                high=float(df["high"].iloc[ob_idx]),
                low=float(df["low"].iloc[ob_idx]),
                time=df.index[ob_idx],
                created_at=df.index[ob_idx],
                displacement_time=disp.bar_time,
                structure_break_time=struct_break_time,
            )
        )
    return order_blocks


def mark_mitigation(order_blocks: list[OrderBlock], df: pd.DataFrame) -> None:
    """Mutates each OB: mitigated once price trades back down into [low, high]
    after the OB's structure break (no lookahead: only bars after break_time)."""
    for ob in order_blocks:
        ref_time = ob.structure_break_time or ob.time
        after = df[df.index > ref_time]
        if after.empty:
            continue
        touch = after[(after["low"] <= ob.high) & (after["high"] >= ob.low)]
        if not touch.empty:
            ob.mitigated = True
            ob.mitigated_at = touch.index[0]


def unmitigated_order_blocks(order_blocks: list[OrderBlock], as_of: pd.Timestamp) -> list[OrderBlock]:
    return [ob for ob in order_blocks if ob.created_at <= as_of and not ob.mitigated]
