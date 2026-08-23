import pytest

from nifty_swing_bot.strategy.gaps import (
    classify_gap,
    classify_sweep_quality,
    compute_gap,
    entry_gap_status,
    requires_full_reconfirmation,
    resolve_sl_execution,
    resolve_tp_execution,
)


def test_classify_gap_bands():
    assert classify_gap(0.2) == "NORMAL"
    assert classify_gap(0.7) == "SMALL"
    assert classify_gap(1.5) == "MODERATE"
    assert classify_gap(3.0) == "LARGE"


def test_compute_gap_direction_and_percent():
    gap = compute_gap(prev_close=1000, open_price=1010)
    assert gap.direction == "UP"
    assert gap.gap_pct == pytest.approx(1.0)
    assert gap.classification == "MODERATE"


def test_requires_full_reconfirmation_only_for_moderate_and_large():
    assert requires_full_reconfirmation(compute_gap(1000, 1003)) is False   # normal
    assert requires_full_reconfirmation(compute_gap(1000, 1015)) is True    # moderate
    assert requires_full_reconfirmation(compute_gap(1000, 1030)) is True    # large


# ---------------------------------------------------------------------
# Section 41 TEST 1: gap clean over the entry zone -> ENTRY MISSED
# ---------------------------------------------------------------------
def test_section41_test1_entry_missed_on_gap_clean_over_zone():
    # Previous Close = 1000, Planned FVG Entry = 1020, Next Open = 1060.
    # The bar never returns down into the zone -> MISSED.
    status = entry_gap_status(
        entry_zone_low=1018, entry_zone_high=1022, open_price=1060, bar_low=1055, bar_high=1065,
    )
    assert status == "MISSED"


def test_entry_fills_intraday_when_price_returns_to_zone():
    status = entry_gap_status(
        entry_zone_low=1018, entry_zone_high=1022, open_price=1060, bar_low=1019, bar_high=1065,
    )
    assert status == "FILLED_INTRADAY"


# ---------------------------------------------------------------------
# Section 41 TEST 2: a gap through SSL is not automatically a sweep.
# classify_sweep_quality only labels it GAP_THROUGH_LIQUIDITY; the signal
# engine still requires reclaim + displacement + MSS on top of this.
# ---------------------------------------------------------------------
def test_section41_test2_gap_through_ssl_not_a_valid_sweep_by_itself():
    quality = classify_sweep_quality(
        sweep_open=940, sweep_high=945, sweep_low=938, sweep_close=942,
        level_price=970, gapped_through=True,
    )
    assert quality == "GAP_THROUGH_LIQUIDITY"
    assert quality != "VALID_SWEEP"
    assert quality != "STRONG_REJECTION"


def test_sweep_quality_breakout_when_not_reclaimed():
    quality = classify_sweep_quality(100, 101, 95, 96, level_price=98, gapped_through=False)
    assert quality == "BREAKOUT"


def test_sweep_quality_strong_rejection_with_large_wick_and_reclaim():
    # open=99, low=90 (big lower wick), close=100 (reclaimed above level 98), small body
    quality = classify_sweep_quality(
        sweep_open=99, sweep_high=101, sweep_low=90, sweep_close=100, level_price=98, gapped_through=False,
    )
    assert quality == "STRONG_REJECTION"


# ---------------------------------------------------------------------
# Section 41 TEST 3: gap-through SL must not report a fill at the exact SL.
# ---------------------------------------------------------------------
def test_section41_test3_gap_through_sl_next_available_price():
    # Entry=1000, SL=970, Previous Close=985, Next Open=940.
    exit_price = resolve_sl_execution(
        sl_price=970, bar_open=940, bar_high=945, bar_low=935, bar_close=938, mode="NEXT_AVAILABLE_PRICE",
    )
    assert exit_price == 940
    assert exit_price != 970


def test_sl_normal_intrabar_breach_fills_at_sl_price():
    exit_price = resolve_sl_execution(
        sl_price=970, bar_open=980, bar_high=982, bar_low=965, bar_close=968, mode="NEXT_AVAILABLE_PRICE",
    )
    assert exit_price == 970


def test_sl_conservative_mode_uses_bar_low():
    exit_price = resolve_sl_execution(970, 980, 982, 960, 968, mode="CONSERVATIVE")
    assert exit_price == 960


def test_sl_bar_close_mode_uses_close():
    exit_price = resolve_sl_execution(970, 940, 945, 935, 938, mode="BAR_CLOSE")
    assert exit_price == 938


# ---------------------------------------------------------------------
# Section 41 TEST 4: TP gap execution model must be defined/documented.
# ---------------------------------------------------------------------
def test_section41_test4_tp_gap_execution_next_available_price():
    exit_price = resolve_tp_execution(
        tp_price=1080, bar_open=1100, bar_high=1105, bar_low=1098, bar_close=1102, mode="NEXT_AVAILABLE_PRICE",
    )
    assert exit_price == 1100  # gapped open beyond TP -> fill at open, not the theoretical TP

    exit_price_normal = resolve_tp_execution(
        tp_price=1080, bar_open=1070, bar_high=1085, bar_low=1065, bar_close=1075, mode="NEXT_AVAILABLE_PRICE",
    )
    assert exit_price_normal == 1080  # reached intrabar without gapping through -> fills at TP
