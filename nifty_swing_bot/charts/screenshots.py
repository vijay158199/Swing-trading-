"""
Section 32: orchestrates screenshot generation --
historical trade chart, equity curve, drawdown chart, individual/latest
setup screenshots -- and writes them under reports/screenshots/ using the
naming convention from Section 32
(`reports/screenshots/RELIANCE_2026-08-20_setup.png`).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.charts.candlestick import nearest_x, plot_candlestick
from nifty_swing_bot.charts.equity_curve import plot_drawdown, plot_equity_curve


def generate_historical_trade_chart(symbol: str, df: pd.DataFrame, trades: list, out_path: Path = None) -> Path:
    """Full price history for `symbol` with every closed backtest trade's
    entry/exit marked."""
    fig, ax = plt.subplots(figsize=(16, 7))
    x_for_time = plot_candlestick(ax, df, width=0.7)

    for t in trades:
        if t.symbol != symbol:
            continue
        xe = nearest_x(x_for_time, t.entry_time)
        xx = nearest_x(x_for_time, t.exit_time)
        if xe is not None:
            ax.scatter([xe], [t.entry_price], marker="^", color="black", s=50, zorder=6)
        if xx is not None:
            color = "green" if t.pnl > 0 else "red"
            ax.scatter([xx], [t.exit_price], marker="v", color=color, s=50, zorder=6)

    ax.set_title(f"{symbol} - Historical Trades")
    fig.tight_layout()

    out_path = Path(out_path) if out_path else config.SCREENSHOTS_DIR / f"{symbol}_historical_trades.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def generate_backtest_screenshots(symbol: str, df: pd.DataFrame, backtest_result) -> dict:
    """Section 32 items 1-3: historical trade chart, equity curve, drawdown chart."""
    paths = {}
    paths["historical_trades"] = generate_historical_trade_chart(symbol, df, backtest_result.trades)
    if not backtest_result.equity_curve.empty:
        paths["equity_curve"] = plot_equity_curve(backtest_result.equity_curve)
        paths["drawdown"] = plot_drawdown(backtest_result.equity_curve)
    return paths


def latest_setup_screenshot_path(symbol: str, as_of: pd.Timestamp) -> Path:
    return config.SCREENSHOTS_DIR / f"{symbol}_{as_of.date().isoformat()}_setup.png"
