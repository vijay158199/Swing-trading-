import pandas as pd

from nifty_swing_bot.strategy.liquidity import (
    build_equal_highs_lows,
    build_liquidity_pool,
    build_previous_period_levels,
    mark_sweeps,
)
from nifty_swing_bot.tests.helpers import make_df


def test_equal_highs_grouped_within_tolerance():
    highs = [10, 11, 12, 20, 12, 11, 10, 11, 12, 20, 12, 11, 10]
    rows = [(h - 0.5, h, h - 1, h - 0.5, 1000) for h in highs]
    df = make_df(rows)

    equal_levels = build_equal_highs_lows(df, "1D")
    equal_highs = [lvl for lvl in equal_levels if lvl.level_type == "EQUAL_HIGHS"]
    assert len(equal_highs) == 1
    assert equal_highs[0].price == 20
    assert equal_highs[0].side == "BSL"


def test_unrelated_highs_not_grouped_as_equal():
    highs = [10, 11, 12, 20, 12, 11, 10, 11, 12, 50, 12, 11, 10]
    rows = [(h - 0.5, h, h - 1, h - 0.5, 1000) for h in highs]
    df = make_df(rows)

    equal_levels = build_equal_highs_lows(df, "1D")
    equal_highs = [lvl for lvl in equal_levels if lvl.level_type == "EQUAL_HIGHS"]
    assert equal_highs == []


def test_previous_day_high_low_levels():
    rows = [(10, 15, 8, 12, 1000), (11, 16, 9, 13, 1000), (12, 17, 10, 14, 1000)]
    df = make_df(rows)
    levels = build_previous_period_levels(df, "1D")
    prev_high = [lvl for lvl in levels if lvl.level_type == "PREV_DAY_HIGH"]
    assert len(prev_high) == 3
    assert prev_high[0].price == 15
    assert prev_high[0].confirmed_at == df.index[0]


def test_mark_sweeps_flags_ssl_break_after_confirmation():
    highs = [10, 11, 12, 13, 12, 11, 10, 9, 8, 7, 6]
    lows = [h - 2 for h in highs]
    rows = [(h - 1, h, l, h - 1, 1000) for h, l in zip(highs, lows)]
    df = make_df(rows)

    pool = build_liquidity_pool(df, "1D")
    mark_sweeps(pool, df, side="SSL")

    swept = [lvl for lvl in pool if lvl.swept]
    # every SSL level whose confirmed_at precedes the later decline should be swept
    assert any(lvl.side == "SSL" for lvl in swept)
    for lvl in swept:
        assert lvl.swept_at > lvl.confirmed_at
