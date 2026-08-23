"""
Regression tests against the *actual* third-party API shapes (jugaad-data's
stock_df() and OpenChart's NSEData.historical()), using mocked return values
shaped exactly like the real libraries produce. These caught real bugs
during integration (a nonexistent NSEData.download() call, a wrong
`exchange=` kwarg, and mishandling of OpenChart's DatetimeIndex-based
return) that pure synthetic-OHLC unit tests could not have caught.
"""

import datetime as dt
from unittest.mock import patch

import pandas as pd
import pytest

pytest.importorskip("jugaad_data")
pytest.importorskip("openchart")

import jugaad_data.nse as nse_mod  # noqa: E402
from openchart import NSEData  # noqa: E402

from nifty_swing_bot.data.downloader import get_multi_timeframe_eod  # noqa: E402
from nifty_swing_bot.data.intraday_downloader import fetch_intraday_1min  # noqa: E402


def _fake_stock_df_response(n=40):
    dates = pd.date_range("2026-06-01", periods=n, freq="B")
    return pd.DataFrame({
        "DATE": dates.date, "SERIES": "EQ",
        "OPEN": 100.0, "HIGH": 105.0, "LOW": 98.0, "PREV. CLOSE": 100.0,
        "LTP": 101.0, "CLOSE": 101.0, "VWAP": 101.0, "VOLUME": 100000,
        "VALUE": 1e7, "NO OF TRADES": 5000, "DELIVERY QTY": 50000,
        "DELIVERY %": 50.0, "SYMBOL": "RELIANCE",
    })


def test_eod_downloader_parses_real_jugaad_data_shape():
    with patch.object(nse_mod, "stock_df", return_value=_fake_stock_df_response()):
        result = get_multi_timeframe_eod("RELIANCE", start=dt.date(2026, 6, 1), end=dt.date(2026, 8, 1))

    assert not result["1D"].empty
    assert list(result["1D"].columns) == ["open", "high", "low", "close", "volume"]
    assert result["1D"].index.tz is not None
    assert not result["1W"].empty
    assert not result["1M"].empty


def _fake_openchart_response():
    idx = pd.date_range("2026-08-20 09:15", periods=100, freq="1min", name="Timestamp")
    return pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000}, index=idx
    )


def test_intraday_downloader_parses_real_openchart_shape_and_calls_correct_api():
    with patch.object(NSEData, "historical", return_value=_fake_openchart_response()) as mock_hist:
        df = fetch_intraday_1min("RELIANCE", start=dt.date(2026, 8, 20), end=dt.date(2026, 8, 20))

    assert len(df) == 100
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.tz is not None

    # must call with the real API's kwarg name (`segment`), not a nonexistent `exchange=`
    _, kwargs = mock_hist.call_args
    assert "segment" in kwargs
    assert "exchange" not in kwargs
