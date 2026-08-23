import pandas as pd

from nifty_swing_bot.data.intraday_downloader import resample_intraday


def _one_session(date_str):
    idx = pd.date_range(f"{date_str} 09:15", f"{date_str} 15:29", freq="1min", tz="Asia/Kolkata")
    return pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1000}, index=idx)


def test_1h_resample_produces_seven_session_anchored_bins():
    # Regression test: a pandas-version-dependent datetime64 storage unit
    # (e.g. microseconds vs nanoseconds) must never cause every 1-minute bar
    # to collapse into a single bin -- see module docstring for the exact
    # 09:15-15:30 session boundaries this must produce.
    df = _one_session("2026-08-20")
    out = resample_intraday(df, "1H")

    assert len(out) == 7
    expected_starts = [
        "09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15",
    ]
    actual_starts = [ts.strftime("%H:%M") for ts in out.index]
    assert actual_starts == expected_starts
    # first six bins are full 60-minute windows; the last is the 15-minute residual
    assert (out["volume"].iloc[:6] == 60000).all()
    assert out["volume"].iloc[6] == 15000


def test_4h_resample_produces_two_session_anchored_bins():
    df = _one_session("2026-08-20")
    out = resample_intraday(df, "4H")

    assert len(out) == 2
    assert out.index[0].strftime("%H:%M") == "09:15"
    assert out.index[1].strftime("%H:%M") == "13:15"
    assert out["volume"].iloc[0] == 240000   # 4h00m
    assert out["volume"].iloc[1] == 135000   # 2h15m residual


def test_multi_day_resample_has_no_cross_day_bin_contamination():
    df = pd.concat([_one_session("2026-08-20"), _one_session("2026-08-21")])
    out = resample_intraday(df, "1H")

    assert len(out) == 14
    days = sorted({ts.date().isoformat() for ts in out.index})
    assert days == ["2026-08-20", "2026-08-21"]


def test_resample_empty_input_returns_empty():
    empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    out = resample_intraday(empty, "1H")
    assert out.empty
