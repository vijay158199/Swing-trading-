"""
Section 19: Volume confirmation.
"""

from __future__ import annotations

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.strategy.indicators import volume_sma


def compute_volume_metrics(df: pd.DataFrame, period: int = None) -> pd.DataFrame:
    period = period if period is not None else config.VOLUME_SMA_PERIOD
    out = df.copy()
    out["volume_sma"] = volume_sma(df, period)
    out["relative_volume"] = out["volume"] / out["volume_sma"]
    out["displacement_volume_ratio"] = out["volume"] / out["volume"].rolling(period, min_periods=period).median()
    return out


def is_volume_spike(relative_volume: float, multiplier: float = None) -> bool:
    multiplier = multiplier if multiplier is not None else config.VOLUME_SPIKE_MULTIPLIER
    return pd.notna(relative_volume) and relative_volume >= multiplier
