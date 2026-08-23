from nifty_swing_bot.strategy.breaker import detect_bullish_breakers, mark_retests
from nifty_swing_bot.strategy.order_block import OrderBlock
from nifty_swing_bot.tests.helpers import make_df


def test_breaker_forms_after_ob_fails_and_price_reclaims():
    rows = [
        (105, 106, 99, 100, 1000),   # index 0: the original OB candle
        (100, 101, 94, 95, 1000),    # index 1: OB fails (close below OB low)
        (95, 111, 95, 110, 1000),    # index 2: price reclaims back above OB high
        (110, 111, 100, 103, 1000),  # index 3: retest of the zone, holds
    ]
    df = make_df(rows)
    ob = OrderBlock(
        timeframe="1D", high=106, low=99, time=df.index[0], created_at=df.index[0],
        displacement_time=df.index[0], structure_break_time=df.index[0],
    )

    breakers = detect_bullish_breakers(df, "1D", [ob])
    assert len(breakers) == 1
    brk = breakers[0]
    assert brk.failed_structure_time == df.index[1]
    assert brk.break_time == df.index[2]

    mark_retests(breakers, df)
    assert brk.retest_time == df.index[3]
    assert brk.confirmed is True


def test_no_breaker_when_ob_never_fails():
    rows = [
        (105, 106, 99, 100, 1000),
        (100, 108, 101, 107, 1000),
        (107, 112, 105, 111, 1000),
    ]
    df = make_df(rows)
    ob = OrderBlock(
        timeframe="1D", high=106, low=99, time=df.index[0], created_at=df.index[0],
        displacement_time=df.index[0], structure_break_time=df.index[0],
    )
    breakers = detect_bullish_breakers(df, "1D", [ob])
    assert breakers == []
