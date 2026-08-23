from nifty_swing_bot.strategy.fvg import detect_bullish_fvgs, mark_fvg_taps_and_fills
from nifty_swing_bot.tests.helpers import make_df


def test_bullish_fvg_detected_when_candle1_high_below_candle3_low():
    rows = [
        (98, 100, 97, 99, 1000),    # candle 1: high = 100
        (99, 108, 99, 107, 2000),   # candle 2: displacement
        (107, 110, 105, 109, 1500),  # candle 3: low = 105 (> candle1 high)
    ]
    df = make_df(rows)
    fvgs = detect_bullish_fvgs(df, "1D")
    assert len(fvgs) == 1
    gap = fvgs[0]
    assert gap.low == 100
    assert gap.high == 105
    assert gap.midpoint == 102.5
    assert gap.size == 5
    assert gap.created_at == df.index[2]


def test_no_fvg_when_candles_overlap():
    rows = [
        (98, 101, 97, 99, 1000),
        (99, 103, 98, 102, 2000),
        (102, 104, 100, 103, 1500),  # low (100) is below candle1 high (101) -> no gap
    ]
    df = make_df(rows)
    fvgs = detect_bullish_fvgs(df, "1D")
    assert fvgs == []


def test_fvg_fill_detected_on_later_retrace():
    rows = [
        (98, 100, 97, 99, 1000),
        (99, 108, 99, 107, 2000),
        (107, 110, 105, 109, 1500),
        (109, 111, 108, 110, 1000),
        (110, 111, 99, 100, 1200),  # trades back down through the gap low (100)
    ]
    df = make_df(rows)
    fvgs = detect_bullish_fvgs(df, "1D")
    mark_fvg_taps_and_fills(fvgs, df)
    assert fvgs[0].filled is True
    assert fvgs[0].filled_at == df.index[4]
