"""
Section 19/29: Excel/CSV report export for a backtest run.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.backtest.engine import BacktestResult


def trades_to_dataframe(result: BacktestResult) -> pd.DataFrame:
    rows = []
    for t in result.trades:
        rows.append(
            {
                "symbol": t.symbol,
                "entry_time": t.entry_time,
                "entry_price": t.entry_price,
                "stop_loss": t.stop_loss,
                "target": t.target,
                "planned_rr": t.planned_rr,
                "exit_time": t.exit_time,
                "exit_price": t.exit_price,
                "exit_reason": t.exit_reason,
                "actual_r": t.actual_r,
                "pnl": t.pnl,
                "quantity": t.quantity,
                "gap_bucket": t.gap_bucket,
                "gap_pct": t.gap_pct,
                "grade": t.grade,
                "score": t.score,
            }
        )
    return pd.DataFrame(rows)


def metrics_to_dataframe(result: BacktestResult) -> pd.DataFrame:
    m = result.metrics
    rows = [
        ("Total Trades", m.total_trades),
        ("Winning Trades", m.winning_trades),
        ("Losing Trades", m.losing_trades),
        ("Win Rate %", round(m.win_rate, 2)),
        ("Loss Rate %", round(m.loss_rate, 2)),
        ("Profit Factor", round(m.profit_factor, 3) if m.profit_factor != float("inf") else "inf"),
        ("Expectancy (R)", round(m.expectancy_r, 3)),
        ("Average R", round(m.average_r, 3)),
        ("Average Win (Rs.)", round(m.average_win, 2)),
        ("Average Loss (Rs.)", round(m.average_loss, 2)),
        ("Max Drawdown %", round(m.max_drawdown_pct, 2)),
        ("Net Profit (Rs.)", round(m.net_profit, 2)),
        ("Gross Profit (Rs.)", round(m.gross_profit, 2)),
        ("Gross Loss (Rs.)", round(m.gross_loss, 2)),
        ("Largest Win (Rs.)", round(m.largest_win, 2)),
        ("Largest Loss (Rs.)", round(m.largest_loss, 2)),
        ("Average Holding (days)", round(m.average_holding_days, 2)),
        ("Trades / Month", round(m.trades_per_month, 2)),
        ("Max Consecutive Wins", m.max_consecutive_wins),
        ("Max Consecutive Losses", m.max_consecutive_losses),
        ("DISCLAIMER", config.DISCLAIMER_BACKTEST),
    ]
    for bucket, wr in m.gap_win_rates.items():
        rows.append((f"{bucket} Win Rate %", round(wr, 2)))
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def data_source_dataframe(result: BacktestResult) -> pd.DataFrame:
    rows = []
    for symbol, info in result.data_source_report.items():
        rows.append(
            {
                "symbol": symbol,
                "1D_range": info.get("1D_range"),
                "4H_range": info.get("4H_range"),
                "1H_range": info.get("1H_range"),
                "intraday_source": info.get("intraday_source"),
                "intraday_available_from": info.get("intraday_available_from"),
            }
        )
    return pd.DataFrame(rows)


def export_backtest_report(result: BacktestResult, label: str, out_dir: Path = None) -> dict:
    """Writes trades.csv + a multi-sheet .xlsx (trades/metrics/data sources) under
    reports/exports/. Returns the paths written."""
    out_dir = out_dir or config.EXPORTS_DIR
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    trades_df = trades_to_dataframe(result)
    metrics_df = metrics_to_dataframe(result)
    sources_df = data_source_dataframe(result)

    csv_path = out_dir / f"{label}_trades_{stamp}.csv"
    trades_df.to_csv(csv_path, index=False)

    xlsx_path = out_dir / f"{label}_backtest_{stamp}.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        trades_df.to_excel(writer, sheet_name="Trades", index=False)
        metrics_df.to_excel(writer, sheet_name="Metrics", index=False)
        sources_df.to_excel(writer, sheet_name="DataSources", index=False)

    return {"csv": csv_path, "xlsx": xlsx_path}
