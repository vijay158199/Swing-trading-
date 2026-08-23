from nifty_swing_bot.strategy.structure import classify_structure, find_bullish_structure_break
from nifty_swing_bot.strategy.swing import SwingPoint
from nifty_swing_bot.tests.helpers import make_df


def test_classify_structure_bearish_lower_high_lower_low():
    df = make_df([(100, 101, 99, 100, 1000)] * 10)
    swings = [
        SwingPoint("1D", "high", 110, 0, df.index[0], df.index[2], 2),
        SwingPoint("1D", "low", 95, 1, df.index[1], df.index[3], 2),
        SwingPoint("1D", "high", 105, 2, df.index[4], df.index[6], 2),
        SwingPoint("1D", "low", 90, 3, df.index[5], df.index[7], 2),
    ]
    assert classify_structure(swings, df.index[7]) == "bearish"


def test_classify_structure_bullish_higher_high_higher_low():
    df = make_df([(100, 101, 99, 100, 1000)] * 10)
    swings = [
        SwingPoint("1D", "high", 100, 0, df.index[0], df.index[2], 2),
        SwingPoint("1D", "low", 90, 1, df.index[1], df.index[3], 2),
        SwingPoint("1D", "high", 110, 2, df.index[4], df.index[6], 2),
        SwingPoint("1D", "low", 95, 3, df.index[5], df.index[7], 2),
    ]
    assert classify_structure(swings, df.index[7]) == "bullish"


def test_classify_structure_unknown_with_insufficient_swings():
    df = make_df([(100, 101, 99, 100, 1000)] * 5)
    swings = [SwingPoint("1D", "high", 100, 0, df.index[0], df.index[2], 2)]
    assert classify_structure(swings, df.index[2]) == "unknown"


def _series_with_one_big_bullish_candle_after_flat(n_flat=19):
    rows = [(100, 101.2, 99.8, 101, 1000) for _ in range(n_flat)]
    rows.append((101, 115.2, 100.8, 115, 5000))
    return make_df(rows)


def test_find_bullish_structure_break_detects_mss_with_displacement():
    df = _series_with_one_big_bullish_candle_after_flat()
    swing_high = SwingPoint(
        timeframe="1D", kind="high", price=105, index=5,
        bar_time=df.index[5], confirmed_at=df.index[7], strength=2,
    )
    event = find_bullish_structure_break(
        df, [swing_high], after_time=df.index[7], timeframe="1D", is_mss_context=True, max_bars_ahead=20,
    )
    assert event is not None
    assert event.event_type == "MSS"
    assert event.broken_price == 105
    assert event.timestamp == df.index[-1]
    assert event.displacement_confirmed is True
    assert event.candle_close == 115


def test_find_bullish_structure_break_returns_none_when_never_broken():
    rows = [(100, 101.2, 99.8, 101, 1000) for _ in range(20)]
    df = make_df(rows)
    swing_high = SwingPoint("1D", "high", 500, 5, df.index[5], df.index[7], 2)
    event = find_bullish_structure_break(df, [swing_high], df.index[7], "1D", is_mss_context=True)
    assert event is None
