from nifty_swing_bot.strategy.displacement import compute_displacement_flags, find_bullish_displacement_after
from nifty_swing_bot.tests.helpers import make_df


def _series_with_one_big_bullish_candle():
    rows = [(100, 101.2, 99.8, 101, 1000) for _ in range(20)]
    rows.append((101, 115.2, 100.8, 115, 5000))  # big bullish displacement candle
    rows += [(115, 115.5, 114.5, 115, 1000) for _ in range(3)]
    return make_df(rows)


def test_big_bullish_candle_flagged_as_displacement():
    df = _series_with_one_big_bullish_candle()
    flagged = compute_displacement_flags(df)
    assert bool(flagged["is_displacement"].iloc[20]) is True
    # the small, uniform candles before it should not be flagged
    assert not flagged["is_displacement"].iloc[:20].any()


def test_find_bullish_displacement_after_returns_correct_bar():
    df = _series_with_one_big_bullish_candle()
    event = find_bullish_displacement_after(df, "1D", after_time=df.index[19], max_bars_ahead=5)
    assert event is not None
    assert event.index == 20
    assert event.bar_time == df.index[20]
    assert event.direction == "bullish"


def test_no_displacement_found_when_none_exists():
    rows = [(100, 101.2, 99.8, 101, 1000) for _ in range(25)]
    df = make_df(rows)
    event = find_bullish_displacement_after(df, "1D", after_time=df.index[19], max_bars_ahead=5)
    assert event is None
