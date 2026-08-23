"""
Section 32: equity curve and drawdown chart generation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from nifty_swing_bot import config


def plot_equity_curve(equity: pd.Series, out_path: Path = None) -> Path:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(equity.index, equity.values, color="#1f77b4", linewidth=1.5)
    ax.set_title("Equity Curve")
    ax.set_ylabel("Account Value (Rs.)")
    ax.axhline(equity.iloc[0] if len(equity) else 0, color="grey", linestyle="--", linewidth=0.8)
    fig.autofmt_xdate()
    fig.tight_layout()

    out_path = Path(out_path) if out_path else config.SCREENSHOTS_DIR / "equity_curve.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_drawdown(equity: pd.Series, out_path: Path = None) -> Path:
    running_max = equity.cummax()
    drawdown_pct = (equity - running_max) / running_max.replace(0, pd.NA) * 100

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(drawdown_pct.index, drawdown_pct.values, 0, color="#ef5350", alpha=0.5)
    ax.plot(drawdown_pct.index, drawdown_pct.values, color="#ef5350", linewidth=1)
    ax.set_title("Drawdown")
    ax.set_ylabel("Drawdown (%)")
    fig.autofmt_xdate()
    fig.tight_layout()

    out_path = Path(out_path) if out_path else config.SCREENSHOTS_DIR / "drawdown.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
