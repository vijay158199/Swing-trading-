"""
Section 17: Bullish Breaker Block detection.

A breaker forms when a previously valid bullish Order Block *fails*
(price closes decisively below the OB's low, invalidating the structure it
was defending) and price then reclaims back above the OB's high with
displacement. The same price zone flips role: what failed as a bullish OB
becomes a bullish breaker/support zone, valid on a later retest.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nifty_swing_bot.strategy.order_block import OrderBlock


@dataclass
class Breaker:
    timeframe: str
    original_ob: OrderBlock
    failed_structure_time: pd.Timestamp    # when the OB's low was closed below (it "failed")
    break_time: pd.Timestamp                # when price reclaimed back above the OB high
    new_role: str = "bullish_support"
    retest_time: pd.Timestamp | None = None
    confirmed: bool = False


def detect_bullish_breakers(
    df: pd.DataFrame,
    timeframe: str,
    order_blocks: list[OrderBlock],
    max_bars_to_fail: int = 15,
    max_bars_to_reclaim: int = 15,
) -> list[Breaker]:
    breakers = []
    for ob in order_blocks:
        after_ob = df[df.index > ob.time].iloc[: max_bars_to_fail + max_bars_to_reclaim]
        if after_ob.empty:
            continue

        failed = after_ob[after_ob["close"] < ob.low].iloc[:1]
        if failed.empty:
            continue
        failed_time = failed.index[0]

        after_fail = df[df.index > failed_time].iloc[:max_bars_to_reclaim]
        reclaim = after_fail[after_fail["close"] > ob.high].iloc[:1]
        if reclaim.empty:
            continue
        break_time = reclaim.index[0]

        breakers.append(
            Breaker(
                timeframe=timeframe,
                original_ob=ob,
                failed_structure_time=failed_time,
                break_time=break_time,
            )
        )
    return breakers


def mark_retests(breakers: list[Breaker], df: pd.DataFrame) -> None:
    """A retest is confirmed if price returns into [ob.low, ob.high] after the
    break and does not close back below ob.low on that visit (i.e. the zone
    actually held as support)."""
    for brk in breakers:
        after = df[df.index > brk.break_time]
        if after.empty:
            continue
        touch = after[(after["low"] <= brk.original_ob.high) & (after["low"] >= brk.original_ob.low)]
        if touch.empty:
            continue
        brk.retest_time = touch.index[0]
        retest_bar = after.loc[brk.retest_time]
        brk.confirmed = bool(retest_bar["close"] >= brk.original_ob.low)


def confirmed_breakers_by(breakers: list[Breaker], as_of: pd.Timestamp) -> list[Breaker]:
    return [b for b in breakers if b.break_time <= as_of]
