"""
Section 10/41 TEST 1: gap-aware ENTRY fill resolution.

Complements backtest/execution.py (which handles gap-through SL/TP once a
position is open) by resolving how -- and whether -- a planned FVG/OB entry
actually fills once price gaps around it. A gap that clears the entry zone
with no later intrabar return produces STATUS = ENTRY MISSED, never a fake
fill at the theoretical price.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nifty_swing_bot.strategy import gaps as gaps_mod


@dataclass
class EntryFillResult:
    status: str                     # "FILLED" | "MISSED"
    fill_time: pd.Timestamp | None
    fill_price: float | None
    bars_waited: int


def resolve_entry_fill(
    zone_low: float,
    zone_high: float,
    entry_df: pd.DataFrame,
    start_time: pd.Timestamp,
    theoretical_entry: float,
    max_bars_to_wait: int = 20,
) -> EntryFillResult:
    """
    Walk `entry_df` forward from `start_time` (already the *next* candle
    after the confirming event, per Section 28A) looking for a real fill.

    * FILLED_AT_OPEN / FILLED_INTRADAY -> fills at the theoretical price if
      price actually traded through it this bar, otherwise at whichever
      zone boundary was actually touched.
    * If the zone is never touched within `max_bars_to_wait` bars -> MISSED.
    """
    window = entry_df[entry_df.index >= start_time].iloc[:max_bars_to_wait]
    bars_seen = 0
    for ts, bar in window.iterrows():
        bars_seen += 1
        status = gaps_mod.entry_gap_status(
            zone_low, zone_high, float(bar["open"]), float(bar["low"]), float(bar["high"])
        )
        if status == "FILLED_AT_OPEN":
            return EntryFillResult("FILLED", ts, float(bar["open"]), bars_seen)
        if status == "FILLED_INTRADAY":
            if bar["low"] <= theoretical_entry <= bar["high"]:
                fill_price = theoretical_entry
            elif float(bar["open"]) > zone_high:
                fill_price = zone_high  # gapped above, retraced back down into the top of the zone
            else:
                fill_price = zone_low   # approached from below, traded up into the bottom of the zone
            return EntryFillResult("FILLED", ts, fill_price, bars_seen)
        # "MISSED" (gapped clean over, no return this bar) or "NOT_REACHED" -> keep waiting.
    return EntryFillResult("MISSED", None, None, bars_seen)
