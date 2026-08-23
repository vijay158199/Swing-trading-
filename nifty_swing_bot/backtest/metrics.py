"""
Section 29/30: backtest performance metrics.

Every number here is computed from actual simulated trades -- nothing is
hard-coded (Section 30 explicitly forbids hard-coding a win rate).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class BacktestMetrics:
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    loss_rate: float = 0.0
    profit_factor: float = 0.0
    expectancy_r: float = 0.0
    average_r: float = 0.0
    average_win: float = 0.0
    average_loss: float = 0.0
    max_drawdown_pct: float = 0.0
    net_profit: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    average_holding_days: float = 0.0
    trades_per_month: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    gap_win_rates: dict = field(default_factory=dict)


def _win_rate(trades: list) -> tuple[int, int, float]:
    wins = sum(1 for t in trades if t.pnl > 0)
    losses = sum(1 for t in trades if t.pnl <= 0)
    total = wins + losses
    return wins, losses, (wins / total * 100 if total else 0.0)


def _max_consecutive(trades: list, is_win: bool) -> int:
    best = cur = 0
    for t in trades:
        outcome = t.pnl > 0
        if outcome == is_win:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def compute_equity_curve(trades: list, starting_capital: float) -> pd.Series:
    trades_sorted = sorted(trades, key=lambda t: t.exit_time)
    if not trades_sorted:
        return pd.Series([starting_capital], index=[pd.Timestamp.now()])

    equity = [starting_capital]
    index = []
    for t in trades_sorted:
        equity.append(equity[-1] + t.pnl)
        index.append(t.exit_time)
    return pd.Series(equity[1:], index=index)


def compute_max_drawdown_pct(equity_curve: pd.Series) -> float:
    if equity_curve.empty:
        return 0.0
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max.replace(0, np.nan)
    return float(abs(drawdown.min()) * 100) if not drawdown.empty else 0.0


def compute_metrics(trades: list, starting_capital: float, months_covered: float = None) -> BacktestMetrics:
    """`trades` is a list of backtest.execution.ClosedTrade."""
    if not trades:
        return BacktestMetrics()

    wins, losses, win_rate = _win_rate(trades)
    win_pnls = [t.pnl for t in trades if t.pnl > 0]
    loss_pnls = [t.pnl for t in trades if t.pnl <= 0]
    gross_profit = sum(win_pnls)
    gross_loss = abs(sum(loss_pnls))
    net_profit = gross_profit - gross_loss
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)

    r_values = [t.actual_r for t in trades]
    average_r = float(np.mean(r_values)) if r_values else 0.0
    win_rate_frac = win_rate / 100.0
    avg_win_r = float(np.mean([t.actual_r for t in trades if t.pnl > 0])) if wins else 0.0
    avg_loss_r = float(np.mean([t.actual_r for t in trades if t.pnl <= 0])) if losses else 0.0
    expectancy_r = win_rate_frac * avg_win_r + (1 - win_rate_frac) * avg_loss_r

    holding = [
        (t.exit_time - t.entry_time).total_seconds() / 86400.0
        for t in trades
        if t.exit_time is not None and t.entry_time is not None
    ]

    equity = compute_equity_curve(trades, starting_capital)
    max_dd = compute_max_drawdown_pct(equity)

    months_covered = months_covered or max(
        1.0,
        (max(t.exit_time for t in trades) - min(t.entry_time for t in trades)).days / 30.44,
    )

    gap_win_rates = {}
    for bucket in ("NO_GAP", "GAP_UP", "GAP_DOWN"):
        bucket_trades = [t for t in trades if t.gap_bucket == bucket]
        if bucket_trades:
            _, _, wr = _win_rate(bucket_trades)
            gap_win_rates[bucket] = wr
    large_gap_trades = [t for t in trades if abs(t.gap_pct) >= 2.0]
    if large_gap_trades:
        _, _, gap_win_rates["LARGE_GAP"] = _win_rate(large_gap_trades)

    return BacktestMetrics(
        total_trades=len(trades),
        winning_trades=wins,
        losing_trades=losses,
        win_rate=win_rate,
        loss_rate=100 - win_rate if (wins + losses) else 0.0,
        profit_factor=profit_factor,
        expectancy_r=expectancy_r,
        average_r=average_r,
        average_win=float(np.mean(win_pnls)) if win_pnls else 0.0,
        average_loss=float(np.mean(loss_pnls)) if loss_pnls else 0.0,
        max_drawdown_pct=max_dd,
        net_profit=net_profit,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        largest_win=max(win_pnls) if win_pnls else 0.0,
        largest_loss=min(loss_pnls) if loss_pnls else 0.0,
        average_holding_days=float(np.mean(holding)) if holding else 0.0,
        trades_per_month=len(trades) / months_covered,
        max_consecutive_wins=_max_consecutive(trades, True),
        max_consecutive_losses=_max_consecutive(trades, False),
        gap_win_rates=gap_win_rates,
    )
