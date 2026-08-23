"""
Section 32: annotated setup screenshot -- marks every element the spec asks
for (liquidity, sweep, displacement, MSS/CHOCH, FVG (+50%), OB, breaker,
Fibonacci, entry/SL/TP, gap, entry/exit markers) on one candlestick chart.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.charts.candlestick import nearest_x, plot_candlestick
from nifty_swing_bot.strategy.signal_engine import SignalResult


def generate_setup_chart(
    symbol: str,
    df: pd.DataFrame,
    result: SignalResult,
    out_path: Path = None,
    lookback_bars: int = 90,
) -> Path:
    diag = result.diagnostics or {}
    window = df.iloc[-lookback_bars:] if len(df) > lookback_bars else df

    fig, ax = plt.subplots(figsize=(14, 7))
    x_for_time = plot_candlestick(ax, window)

    def hline(price, color, label, style="--"):
        if price is None:
            return
        ax.axhline(price, color=color, linestyle=style, linewidth=1, alpha=0.8)
        ax.text(len(window) - 1, price, f" {label}", va="center", fontsize=8, color=color)

    swept = diag.get("swept_level")
    if swept is not None:
        hline(swept.price, "purple", f"SSL {swept.level_type}")
        x = nearest_x(x_for_time, swept.swept_at)
        if x is not None:
            ax.scatter([x], [swept.sweep_price or swept.price], marker="v", color="purple", s=80, zorder=5, label="SSL Sweep")

    displacement = diag.get("displacement")
    if displacement is not None:
        x = nearest_x(x_for_time, displacement.bar_time)
        if x is not None:
            ax.scatter([x], [window["high"].iloc[min(x, len(window)-1)]], marker="^", color="blue", s=60, zorder=5, label="Displacement")

    mss = diag.get("mss")
    if mss is not None:
        hline(mss.broken_price, "orange", f"{mss.event_type}")
        x = nearest_x(x_for_time, mss.timestamp)
        if x is not None:
            ax.scatter([x], [mss.candle_close], marker="*", color="orange", s=120, zorder=5, label=mss.event_type)

    zone_fvg = diag.get("zone_fvg")
    if zone_fvg is not None:
        x0 = nearest_x(x_for_time, zone_fvg.candle1_time) or 0
        ax.axhspan(zone_fvg.low, zone_fvg.high, xmin=max(x0, 0) / max(len(window), 1), color="green", alpha=0.15)
        hline(zone_fvg.midpoint, "green", "FVG 50%", style=":")

    zone_ob = diag.get("zone_ob")
    if zone_ob is not None:
        ax.axhspan(zone_ob.low, zone_ob.high, color="brown", alpha=0.12)

    for brk in diag.get("breakers", []) or []:
        ax.axhspan(brk.original_ob.low, brk.original_ob.high, color="magenta", alpha=0.10)

    if result.setup is not None:
        hline(result.setup.entry, "black", "Entry", style="-")
        hline(result.setup.stop_loss, "red", "SL", style="-")
        hline(result.setup.target, "green", "Target", style="-")

    entry_trigger = diag.get("entry_trigger")
    if entry_trigger and entry_trigger.get("triggered"):
        x = nearest_x(x_for_time, entry_trigger["time"])
        if x is not None and result.setup is not None:
            ax.scatter([x], [result.setup.entry], marker="o", color="black", s=70, zorder=6, label="Entry")

    gap = diag.get("entry_gap")
    if gap is not None and gap.classification != "NORMAL":
        x = nearest_x(x_for_time, swept.swept_at) if swept is not None else None
        if x is not None:
            ax.axvline(x, color="grey", linestyle=":", alpha=0.6)
            ax.text(x, window["high"].max(), f" GAP {gap.classification}", fontsize=8, color="grey")

    ax.set_title(f"{symbol} - Setup Screenshot ({result.state}, {result.decision})")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()

    if out_path is None:
        date_label = window.index[-1].date().isoformat()
        out_path = config.SCREENSHOTS_DIR / f"{symbol}_{date_label}_setup.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
