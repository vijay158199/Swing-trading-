"""
Section 14: MSS / CHOCH / BOS -- objective, programmable market-structure
break definitions.

  Bullish MSS   -- after an SSL sweep, price breaks a relevant confirmed
                   swing high with strong displacement.
  Bullish CHOCH -- price breaks the most recent meaningful lower high
                   following bearish structure (a trend-change break).
  Bullish BOS   -- price breaks an established bullish structure high
                   (a trend-continuation break).

Every event records broken price, timestamp, previous/new structure,
displacement status and candle close. Detection only ever looks at bars
strictly after the reference point being evaluated, so it cannot repaint.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nifty_swing_bot.strategy.displacement import compute_displacement_flags
from nifty_swing_bot.strategy.swing import SwingPoint


@dataclass
class StructureEvent:
    timeframe: str
    event_type: str        # "MSS" | "CHOCH" | "BOS"
    direction: str          # "bullish"
    broken_price: float
    broken_swing: SwingPoint
    timestamp: pd.Timestamp
    previous_structure: str
    new_structure: str
    displacement_confirmed: bool
    candle_close: float


def classify_structure(swings: list[SwingPoint], as_of: pd.Timestamp) -> str:
    """bullish (HH+HL) / bearish (LH+LL) / ranging / unknown, using the last
    two confirmed swing highs and lows as of `as_of`."""
    highs = sorted(
        [s for s in swings if s.kind == "high" and s.confirmed_at <= as_of], key=lambda s: s.bar_time
    )[-2:]
    lows = sorted(
        [s for s in swings if s.kind == "low" and s.confirmed_at <= as_of], key=lambda s: s.bar_time
    )[-2:]
    if len(highs) < 2 or len(lows) < 2:
        return "unknown"

    higher_high = highs[-1].price > highs[-2].price
    higher_low = lows[-1].price > lows[-2].price
    lower_high = highs[-1].price < highs[-2].price
    lower_low = lows[-1].price < lows[-2].price

    if higher_high and higher_low:
        return "bullish"
    if lower_high and lower_low:
        return "bearish"
    return "ranging"


def find_bullish_structure_break(
    df: pd.DataFrame,
    swings: list[SwingPoint],
    after_time: pd.Timestamp,
    timeframe: str,
    is_mss_context: bool = False,
    max_bars_ahead: int = 30,
    flagged: pd.DataFrame | None = None,
) -> StructureEvent | None:
    """
    Find the first confirmed break above the nearest swing high that was
    already confirmed as of `after_time`. Classified as MSS when the caller
    signals this break is being evaluated in a post-sweep context
    (`is_mss_context=True`, Section 3's SSL sweep -> MSS chain); otherwise
    classified as CHOCH (trend reversal) or BOS (trend continuation) purely
    from prior market structure. Pass `flagged` (compute_displacement_flags(df))
    when checking many swings on one frame.
    """
    candidate_highs = [s for s in swings if s.kind == "high" and s.confirmed_at <= after_time]
    if not candidate_highs:
        return None
    target = max(candidate_highs, key=lambda s: s.bar_time)

    window = df[df.index > after_time].iloc[:max_bars_ahead]
    if window.empty:
        return None
    breaks = window[window["close"] > target.price]
    if breaks.empty:
        return None

    ts = breaks.index[0]
    close_price = float(breaks["close"].iloc[0])

    flagged = compute_displacement_flags(df) if flagged is None else flagged
    displacement_confirmed = bool(flagged.loc[ts, "is_displacement"]) if ts in flagged.index else False

    prev_structure = classify_structure(swings, after_time)

    if is_mss_context:
        event_type = "MSS"
    elif prev_structure == "bearish":
        event_type = "CHOCH"
    else:
        event_type = "BOS"

    new_structure = classify_structure(swings, ts)

    return StructureEvent(
        timeframe=timeframe,
        event_type=event_type,
        direction="bullish",
        broken_price=target.price,
        broken_swing=target,
        timestamp=ts,
        previous_structure=prev_structure,
        new_structure=new_structure if new_structure != "unknown" else "bullish",
        displacement_confirmed=displacement_confirmed,
        candle_close=close_price,
    )
