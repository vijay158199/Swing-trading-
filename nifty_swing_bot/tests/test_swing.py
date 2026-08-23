import pandas as pd

from nifty_swing_bot.strategy.swing import detect_swings, swings_confirmed_by
from nifty_swing_bot.tests.helpers import make_df


def _peak_rows():
    highs = [10, 11, 12, 13, 20, 13, 12, 11, 10]
    rows = [(h - 0.5, h, h - 1, h - 0.5, 1000) for h in highs]
    return rows


def test_swing_high_detected_at_correct_index():
    df = make_df(_peak_rows())
    swings = detect_swings(df, "1D", pivot_left=2, pivot_right=2)
    highs = [s for s in swings if s.kind == "high"]
    assert len(highs) == 1
    assert highs[0].price == 20
    assert highs[0].index == 4


def test_swing_confirmation_timestamp_is_after_bar_time():
    df = make_df(_peak_rows())
    swings = detect_swings(df, "1D", pivot_left=2, pivot_right=2)
    high = [s for s in swings if s.kind == "high"][0]
    assert high.confirmed_at == df.index[4 + 2]
    assert high.confirmed_at > high.bar_time


def test_no_lookahead_swing_not_visible_before_confirmation():
    df = make_df(_peak_rows())
    swings = detect_swings(df, "1D", pivot_left=2, pivot_right=2)
    high = [s for s in swings if s.kind == "high"][0]

    # One bar before confirmation: not yet knowable.
    as_of_early = df.index[4 + 1]
    assert high not in swings_confirmed_by(swings, as_of_early)

    # At/after confirmation: knowable.
    as_of_confirmed = df.index[4 + 2]
    assert high in swings_confirmed_by(swings, as_of_confirmed)


def test_no_swings_on_flat_or_short_series():
    rows = [(10, 10.5, 9.5, 10, 1000)] * 3
    df = make_df(rows)
    swings = detect_swings(df, "1D")
    assert swings == []
