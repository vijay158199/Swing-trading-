import pandas as pd

from nifty_swing_bot.backtest.execution import run_trade_lifecycle
from nifty_swing_bot.backtest.gap_execution import resolve_entry_fill
from nifty_swing_bot.backtest.metrics import compute_metrics
from nifty_swing_bot.tests.helpers import make_df


def test_trade_lifecycle_hits_target_normally():
    rows = [
        (100, 101, 99, 100, 1000),   # entry day
        (100, 102, 99, 101, 1000),
        (101, 106, 100, 105, 1000),  # target (105) reached intrabar, no gap
    ]
    df = make_df(rows)
    trade = run_trade_lifecycle(
        symbol="TEST", entry_time=df.index[0], entry_price=100, stop_loss=90, target=105,
        quantity=10, daily_df=df,
    )
    assert trade.exit_reason == "TARGET_HIT"
    assert trade.exit_price == 105
    assert trade.pnl == (105 - 100) * 10


def test_trade_lifecycle_gap_through_stop_uses_open_not_theoretical_sl():
    rows = [
        (100, 101, 99, 100, 1000),   # entry day
        (100, 102, 99, 101, 1000),
        (85, 87, 83, 86, 1000),      # gaps open well below SL (90)
    ]
    df = make_df(rows)
    trade = run_trade_lifecycle(
        symbol="TEST", entry_time=df.index[0], entry_price=100, stop_loss=90, target=120,
        quantity=10, daily_df=df,
    )
    assert trade.exit_reason == "STOP_HIT"
    assert trade.exit_price == 85  # bar open, not the impossible 90 fill
    assert trade.exit_price != 90


def test_trade_lifecycle_stop_and_target_same_bar_assumes_stop_first():
    rows = [
        (100, 101, 99, 100, 1000),
        (100, 110, 85, 105, 1000),   # both SL (90) and target (105) touched in one bar
    ]
    df = make_df(rows)
    trade = run_trade_lifecycle(
        symbol="TEST", entry_time=df.index[0], entry_price=100, stop_loss=90, target=105,
        quantity=10, daily_df=df,
    )
    assert trade.exit_reason == "STOP_HIT"


def test_entry_fill_resolution_missed_when_gap_never_returns():
    rows = [(1060, 1065, 1058, 1062, 1000)]  # gaps clean over the 1018-1022 zone, never returns
    df = make_df(rows, freq="h")
    result = resolve_entry_fill(
        zone_low=1018, zone_high=1022, entry_df=df, start_time=df.index[0], theoretical_entry=1020,
    )
    assert result.status == "MISSED"


def test_entry_fill_resolution_fills_when_zone_touched():
    rows = [(1015, 1025, 1017, 1023, 1000)]  # trades through the zone
    df = make_df(rows, freq="h")
    result = resolve_entry_fill(
        zone_low=1018, zone_high=1022, entry_df=df, start_time=df.index[0], theoretical_entry=1020,
    )
    assert result.status == "FILLED"
    assert result.fill_price == 1020


def test_compute_metrics_win_rate_and_profit_factor():
    winning_df = make_df([(100, 101, 99, 100, 1), (100, 112, 99, 111, 1)])
    losing_df = make_df([(100, 101, 99, 100, 1), (100, 91, 85, 89, 1)])
    trades = [
        run_trade_lifecycle("A", winning_df.index[0], 100, 90, 110, 10, winning_df),
        run_trade_lifecycle("B", losing_df.index[0], 100, 90, 110, 10, losing_df),
    ]
    metrics = compute_metrics(trades, starting_capital=20000)
    assert metrics.total_trades == 2
    assert metrics.winning_trades == 1
    assert metrics.losing_trades == 1
    assert metrics.win_rate == 50.0
    assert metrics.profit_factor > 0
