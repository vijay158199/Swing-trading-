from nifty_swing_bot.strategy.displacement import DisplacementEvent
from nifty_swing_bot.strategy.order_block import detect_bullish_order_blocks, mark_mitigation
from nifty_swing_bot.strategy.structure import StructureEvent
from nifty_swing_bot.tests.helpers import make_df


def _sample_df():
    rows = [
        (105, 106, 99, 100, 1000),   # index 0: bearish candle -> OB candidate
        (100, 116, 99, 115, 3000),   # index 1: bullish displacement
        (115, 120, 114, 119, 1500),  # index 2: continuation / structure break bar
        (119, 118, 102, 110, 1200),  # index 3: retracement back into the OB zone
    ]
    return make_df(rows)


def test_order_block_detected_with_displacement_and_structure_break():
    df = _sample_df()
    disp = DisplacementEvent(
        timeframe="1D", index=1, bar_time=df.index[1], body_size=15, atr=5.0,
        body_atr_ratio=3.0, volume=3000, close_location=0.94, consecutive_count=1, direction="bullish",
    )
    structure_events = [
        StructureEvent(
            timeframe="1D", event_type="MSS", direction="bullish", broken_price=106,
            broken_swing=None, timestamp=df.index[2], previous_structure="bearish",
            new_structure="bullish", displacement_confirmed=True, candle_close=119,
        )
    ]

    obs = detect_bullish_order_blocks(df, "1D", [disp], structure_events)
    assert len(obs) == 1
    ob = obs[0]
    assert ob.high == 106
    assert ob.low == 99
    assert ob.time == df.index[0]
    assert ob.structure_break_time == df.index[2]


def test_order_block_rejected_without_structure_break():
    df = _sample_df()
    disp = DisplacementEvent(
        timeframe="1D", index=1, bar_time=df.index[1], body_size=15, atr=5.0,
        body_atr_ratio=3.0, volume=3000, close_location=0.94, consecutive_count=1, direction="bullish",
    )
    obs = detect_bullish_order_blocks(df, "1D", [disp], structure_events=None)
    assert obs == []


def test_order_block_mitigation_marked_on_retracement():
    df = _sample_df()
    disp = DisplacementEvent(
        timeframe="1D", index=1, bar_time=df.index[1], body_size=15, atr=5.0,
        body_atr_ratio=3.0, volume=3000, close_location=0.94, consecutive_count=1, direction="bullish",
    )
    structure_events = [
        StructureEvent(
            timeframe="1D", event_type="MSS", direction="bullish", broken_price=106,
            broken_swing=None, timestamp=df.index[2], previous_structure="bearish",
            new_structure="bullish", displacement_confirmed=True, candle_close=119,
        )
    ]
    obs = detect_bullish_order_blocks(df, "1D", [disp], structure_events)
    mark_mitigation(obs, df)
    assert obs[0].mitigated is True
    assert obs[0].mitigated_at == df.index[3]
