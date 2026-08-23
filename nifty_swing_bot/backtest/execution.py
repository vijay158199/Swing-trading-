"""
Section 11/24/25/26: realistic trade lifecycle simulation.

Manages an open position bar-by-bar on daily data (this is a swing system;
positions are held for days, not intraday), applying the same
gap-aware SL/TP execution rules used to reason about entries (Section 41
TEST 3/4). If both the stop and the target could technically be touched in
the same bar, the stop is assumed to fill first -- the conservative
assumption for a backtester that must not overstate performance.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.strategy import gaps as gaps_mod


@dataclass
class ClosedTrade:
    symbol: str
    entry_time: pd.Timestamp
    entry_price: float
    stop_loss: float
    target: float
    quantity: int
    planned_rr: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str  # "TARGET_HIT" | "STOP_HIT" | "TIME_EXIT"
    actual_r: float
    pnl: float
    gap_bucket: str = "NO_GAP"
    gap_pct: float = 0.0
    grade: str | None = None
    score: float | None = None


def run_trade_lifecycle(
    symbol: str,
    entry_time: pd.Timestamp,
    entry_price: float,
    stop_loss: float,
    target: float,
    quantity: int,
    daily_df: pd.DataFrame,
    sl_mode: str = None,
    tp_mode: str = None,
    max_holding_bars: int = 60,
    grade: str = None,
    score: float = None,
) -> ClosedTrade:
    """
    Walk forward from the first daily bar strictly after `entry_time`,
    applying gap-aware SL/TP resolution. Never assumes a fill at the
    theoretical SL/TP price when the bar gapped through it.
    """
    sl_mode = sl_mode or config.SL_EXECUTION_MODE
    tp_mode = tp_mode or config.TP_EXECUTION_MODE
    planned_risk = entry_price - stop_loss
    planned_rr = (target - entry_price) / planned_risk if planned_risk > 0 else 0.0

    forward = daily_df[daily_df.index > entry_time].iloc[:max_holding_bars]

    # gap classification for the entry bar itself, for gap-statistics bucketing (Section 12)
    gap_bucket, gap_pct = "NO_GAP", 0.0
    idx_pos = daily_df.index.get_indexer([entry_time])
    if len(idx_pos) and idx_pos[0] > 0:
        prev_close = float(daily_df["close"].iloc[idx_pos[0] - 1])
        entry_open = float(daily_df["open"].iloc[idx_pos[0]])
        gap = gaps_mod.compute_gap(prev_close, entry_open)
        gap_bucket = gaps_mod.gap_bucket_for_trade(gap)
        gap_pct = gap.gap_pct

    for ts, bar in forward.iterrows():
        hit_stop = bar["low"] <= stop_loss
        hit_target = bar["high"] >= target

        if hit_stop:
            exit_price = gaps_mod.resolve_sl_execution(
                stop_loss, float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"]), sl_mode
            )
            actual_r = (exit_price - entry_price) / planned_risk if planned_risk > 0 else 0.0
            return ClosedTrade(
                symbol=symbol, entry_time=entry_time, entry_price=entry_price,
                stop_loss=stop_loss, target=target, quantity=quantity, planned_rr=planned_rr,
                exit_time=ts, exit_price=exit_price, exit_reason="STOP_HIT",
                actual_r=actual_r, pnl=(exit_price - entry_price) * quantity,
                gap_bucket=gap_bucket, gap_pct=gap_pct, grade=grade, score=score,
            )

        if hit_target:
            exit_price = gaps_mod.resolve_tp_execution(
                target, float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"]), tp_mode
            )
            actual_r = (exit_price - entry_price) / planned_risk if planned_risk > 0 else 0.0
            return ClosedTrade(
                symbol=symbol, entry_time=entry_time, entry_price=entry_price,
                stop_loss=stop_loss, target=target, quantity=quantity, planned_rr=planned_rr,
                exit_time=ts, exit_price=exit_price, exit_reason="TARGET_HIT",
                actual_r=actual_r, pnl=(exit_price - entry_price) * quantity,
                gap_bucket=gap_bucket, gap_pct=gap_pct, grade=grade, score=score,
            )

    # Neither hit within the holding window -> close at the last available price.
    if forward.empty:
        exit_time, exit_price = entry_time, entry_price
    else:
        exit_time = forward.index[-1]
        exit_price = float(forward["close"].iloc[-1])
    actual_r = (exit_price - entry_price) / planned_risk if planned_risk > 0 else 0.0
    return ClosedTrade(
        symbol=symbol, entry_time=entry_time, entry_price=entry_price,
        stop_loss=stop_loss, target=target, quantity=quantity, planned_rr=planned_rr,
        exit_time=exit_time, exit_price=exit_price, exit_reason="TIME_EXIT",
        actual_r=actual_r, pnl=(exit_price - entry_price) * quantity,
        gap_bucket=gap_bucket, gap_pct=gap_pct, grade=grade, score=score,
    )
