import pandas as pd

from nifty_swing_bot.strategy.signal_engine import (
    calculate_position_size,
    evaluate_same_candle_rule,
    evaluate_symbol,
)
from nifty_swing_bot.tests.helpers import make_df


# ---------------------------------------------------------------------
# Section 24: position sizing
# ---------------------------------------------------------------------
def test_position_size_rounds_down_to_whole_shares():
    qty, risk_amount = calculate_position_size(capital=20000, risk_pct=1.0, entry=100, stop_loss=93)
    # risk_amount = 200, per-share risk = 7 -> 28.57 -> rounds down to 28
    assert risk_amount == 200
    assert qty == 28


def test_position_size_zero_when_sl_equals_entry():
    qty, risk_amount = calculate_position_size(capital=20000, risk_pct=1.0, entry=100, stop_loss=100)
    assert qty == 0


# ---------------------------------------------------------------------
# Section 28A / Section 41 TEST 5: same-candle entry rejection
# ---------------------------------------------------------------------
def test_section41_test5_same_candle_tap_is_not_a_valid_trigger():
    rows = [
        (100, 106, 99, 105, 1000),   # confirming candle -- ALSO touches the zone intra-candle
        (110, 115, 109, 114, 1000),  # next candle -- price has moved away, zone not touched
    ]
    df = make_df(rows, freq="h")
    result = evaluate_same_candle_rule(df, confirming_event_time=df.index[0], zone_low=102, zone_high=104)
    assert result["triggered"] is False


def test_entry_triggers_on_next_candle_that_touches_zone():
    rows = [
        (100, 106, 99, 105, 1000),   # confirming candle -- touches zone (same-candle, ignored)
        (105, 107, 101, 106, 1000),  # next candle -- also touches zone -> valid trigger
    ]
    df = make_df(rows, freq="h")
    result = evaluate_same_candle_rule(df, confirming_event_time=df.index[0], zone_low=102, zone_high=104)
    assert result["triggered"] is True
    assert result["index"] == 1
    assert result["time"] == df.index[1]


def test_allow_same_candle_entry_when_explicitly_enabled():
    rows = [(100, 106, 99, 105, 1000), (110, 115, 109, 114, 1000)]
    df = make_df(rows, freq="h")
    result = evaluate_same_candle_rule(
        df, confirming_event_time=df.index[0], zone_low=102, zone_high=104, allow_same_candle=True,
    )
    assert result["triggered"] is True
    assert result["index"] == 0


# ---------------------------------------------------------------------
# End-to-end (no-lookahead) pipeline smoke test on synthetic daily data.
#
# Builds: a confirmed swing high (BSL target) -> a confirmed swing low
# (SSL) -> a flat consolidation -> an SSL sweep -> reclaim + bullish
# displacement -> a bullish MSS breaking back above the swing high.
# With no 4H/1H data supplied, the pipeline must stop at MSS_CONFIRMED
# and explicitly report intraday data as unavailable (Section 2A/47) --
# never fabricate a 4H/1H entry from daily data.
# ---------------------------------------------------------------------
def _build_synthetic_daily():
    rows = [
        (108, 110, 107, 109, 1000),   # 0
        (109, 113, 108, 112, 1000),   # 1
        (112, 117, 111, 116, 1000),   # 2
        (116, 120, 115, 119, 1000),   # 3
        (119, 123, 118, 122, 1000),   # 4
        (122, 130, 121, 127, 1000),   # 5  swing HIGH = 130
        (127, 128, 120, 122, 1000),   # 6
        (122, 123, 115, 117, 1000),   # 7  (swing high confirmed here)
        (117, 118, 109, 111, 1000),   # 8
        (111, 112, 104, 106, 1000),   # 9
        (106, 107, 99, 101, 1000),    # 10
        (101, 102, 95, 97, 1000),     # 11
        (97, 101, 90, 93, 1000),      # 12  swing LOW = 90
        (93, 99.5, 92, 95, 1000),     # 13
        (95, 98.5, 94, 97, 1000),     # 14  (swing low confirmed here)
    ]
    rows += [(97, 98.2, 96.8, 98, 1000)] * 19   # 15-33: flat consolidation
    rows += [
        (98, 99, 85, 88, 1000),       # 34: SSL sweep (low 85 < 90)
        (88, 99, 85, 97, 1000),       # 35: reclaim + bullish displacement
        (97, 102, 96, 101, 1000),     # 36
        (101, 107, 100, 106, 1000),   # 37
        (106, 113, 105, 112, 1000),   # 38
        (112, 120, 111, 119, 1000),   # 39
        (119, 136, 118, 133, 1000),   # 40: breaks above swing high 130 -> MSS
    ]
    return make_df(rows)


def test_pipeline_stops_at_mss_confirmed_without_intraday_data():
    df = _build_synthetic_daily()
    result = evaluate_symbol("TESTSTOCK", {"1D": df}, as_of=df.index[-1], capital=20000, risk_pct=1.0)

    assert result.state == "MSS_CONFIRMED"
    assert result.decision == "WATCHLIST"
    assert any("intraday" in r.lower() for r in result.reasons)

    diag = result.diagnostics
    assert diag["swept_level"] is not None
    assert diag["displacement"].bar_time == df.index[35]
    assert diag["mss"].event_type == "MSS"
    assert diag["mss"].broken_price == 130
    assert diag["mss"].timestamp == df.index[40]
    assert diag["mss"].displacement_confirmed is True


def test_pipeline_no_trade_when_no_recent_sweep():
    rows = [(100, 101.2, 99.8, 101, 1000) for _ in range(30)]
    df = make_df(rows)
    result = evaluate_symbol("FLATSTOCK", {"1D": df}, as_of=df.index[-1])
    assert result.decision == "NO_TRADE"
    assert "sweep" in result.reasons[0].lower()
