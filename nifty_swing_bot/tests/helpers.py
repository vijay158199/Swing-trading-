"""Small synthetic-data helpers shared by the test suite."""

import pandas as pd


def make_df(rows, start="2024-01-01", freq="D", tz="Asia/Kolkata"):
    """rows: list of (open, high, low, close, volume) tuples."""
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz=tz)
    df = pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close", "volume"])
    return df


def flat_candle(price, vol=100000):
    return (price, price + 0.5, price - 0.5, price, vol)
