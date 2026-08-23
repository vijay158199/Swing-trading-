"""
Section 32: candlestick rendering primitive shared by setup_chart.py and
screenshots.py. Plain matplotlib (integer x-axis, no calendar gaps) so
overlay annotations (liquidity lines, FVG boxes, entry/SL/TP) line up
exactly with the candle they belong to.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: no display server in this environment

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

UP_COLOR = "#26a69a"
DOWN_COLOR = "#ef5350"


def plot_candlestick(ax: plt.Axes, df: pd.DataFrame, width: float = 0.6) -> dict:
    """
    Draws candles at integer x positions 0..len(df)-1 on `ax`.
    Returns {timestamp: x_position} so callers can map event times to x.
    """
    x_for_time = {}
    for i, (ts, row) in enumerate(df.iterrows()):
        x_for_time[ts] = i
        color = UP_COLOR if row["close"] >= row["open"] else DOWN_COLOR
        ax.plot([i, i], [row["low"], row["high"]], color=color, linewidth=1, zorder=2)
        body_low = min(row["open"], row["close"])
        body_height = max(abs(row["close"] - row["open"]), 1e-6)
        ax.add_patch(
            Rectangle((i - width / 2, body_low), width, body_height, facecolor=color, edgecolor=color, zorder=3)
        )

    n = len(df)
    tick_step = max(1, n // 10)
    tick_positions = list(range(0, n, tick_step))
    tick_labels = [df.index[i].strftime("%Y-%m-%d") for i in tick_positions]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right")
    ax.set_xlim(-1, n)
    return x_for_time


def nearest_x(x_for_time: dict, ts: pd.Timestamp) -> int | None:
    if ts is None:
        return None
    if ts in x_for_time:
        return x_for_time[ts]
    keys = sorted(x_for_time.keys())
    for k in keys:
        if k >= ts:
            return x_for_time[k]
    return x_for_time[keys[-1]] if keys else None
