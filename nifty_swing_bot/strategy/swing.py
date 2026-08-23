"""
Section 5: Swing detection using confirmed pivot logic.

A swing high/low at bar i is only "confirmed" once `pivot_right` bars to its
right have closed -- i.e. at bar (i + pivot_right). Every SwingPoint carries
both its `bar_time` (when the extreme actually printed) and its
`confirmed_at` (when it became knowable). Any consumer that filters on
`confirmed_at <= current_time` is automatically lookahead-safe; this is the
single mechanism the rest of the strategy relies on to avoid repainting.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nifty_swing_bot import config


@dataclass
class SwingPoint:
    timeframe: str
    kind: str            # "high" | "low"
    price: float
    index: int            # positional index into the source dataframe
    bar_time: pd.Timestamp
    confirmed_at: pd.Timestamp
    strength: int          # number of bars actually beaten on each side (>= pivot_left/right)

    def to_dict(self) -> dict:
        return {
            "timeframe": self.timeframe,
            "kind": self.kind,
            "price": self.price,
            "index": self.index,
            "bar_time": self.bar_time,
            "confirmed_at": self.confirmed_at,
            "strength": self.strength,
        }


def detect_swings(
    df: pd.DataFrame,
    timeframe: str,
    pivot_left: int = None,
    pivot_right: int = None,
) -> list[SwingPoint]:
    """
    Detect confirmed swing highs/lows over the full `df`.

    This may be called once on the complete historical frame -- lookahead
    safety comes from consumers respecting `confirmed_at`, not from
    truncating the input here. That keeps the same function usable by both
    the backtester (which walks time forward and filters by confirmed_at)
    and the live engine (where "now" is naturally the last available bar).
    """
    pivot_left = pivot_left if pivot_left is not None else config.PIVOT_LEFT
    pivot_right = pivot_right if pivot_right is not None else config.PIVOT_RIGHT

    swings: list[SwingPoint] = []
    n = len(df)
    if n < pivot_left + pivot_right + 1:
        return swings

    highs = df["high"].values
    lows = df["low"].values
    times = df.index

    for i in range(pivot_left, n - pivot_right):
        window_high = highs[i - pivot_left : i + pivot_right + 1]
        window_low = lows[i - pivot_left : i + pivot_right + 1]

        if highs[i] == window_high.max() and (highs[i] > window_high[:pivot_left]).all() and (
            highs[i] > window_high[pivot_left + 1 :]
        ).all():
            swings.append(
                SwingPoint(
                    timeframe=timeframe,
                    kind="high",
                    price=float(highs[i]),
                    index=i,
                    bar_time=times[i],
                    confirmed_at=times[i + pivot_right],
                    strength=pivot_right,
                )
            )

        if lows[i] == window_low.min() and (lows[i] < window_low[:pivot_left]).all() and (
            lows[i] < window_low[pivot_left + 1 :]
        ).all():
            swings.append(
                SwingPoint(
                    timeframe=timeframe,
                    kind="low",
                    price=float(lows[i]),
                    index=i,
                    bar_time=times[i],
                    confirmed_at=times[i + pivot_right],
                    strength=pivot_right,
                )
            )

    swings.sort(key=lambda s: s.bar_time)
    return swings


def swings_confirmed_by(swings: list[SwingPoint], as_of: pd.Timestamp) -> list[SwingPoint]:
    """Filter to only swings knowable as of `as_of` -- the no-lookahead gate."""
    return [s for s in swings if s.confirmed_at <= as_of]


def most_recent_swing(
    swings: list[SwingPoint], as_of: pd.Timestamp, kind: str
) -> SwingPoint | None:
    candidates = [s for s in swings_confirmed_by(swings, as_of) if s.kind == kind]
    return candidates[-1] if candidates else None
