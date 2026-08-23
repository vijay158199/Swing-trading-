"""
Section 27/46: backtest engine.

Walks a unified trading calendar forward one day at a time and calls
`strategy.signal_engine.evaluate_symbol()` for every candidate symbol --
the exact same function the live monitor uses (Section 27/47: never a
separate simplified backtest-only rule set). Enforces Section 23's monthly
trade cap, Section 15's per-stock-per-month cap, and Section 42's
correlation control before materializing accepted setups into simulated
trades via `backtest.execution.run_trade_lifecycle`.

Trade management (SL/TP checks) is done on daily bars: this is a swing
system with multi-day holds, so once a setup is accepted on day `as_of`
using its already-1H-confirmed entry price, its exit is walked forward
day by day rather than re-simulating intrabar ticks.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.backtest.execution import ClosedTrade, run_trade_lifecycle
from nifty_swing_bot.backtest.metrics import BacktestMetrics, compute_equity_curve, compute_metrics
from nifty_swing_bot.strategy.signal_engine import SignalResult, evaluate_symbol
from nifty_swing_bot.utils import get_logger

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    trades: list
    metrics: BacktestMetrics
    signals_log: list
    equity_curve: pd.Series
    data_source_report: dict


def _daily_returns(daily_df: pd.DataFrame) -> pd.Series:
    return daily_df["close"].pct_change()


def _is_correlated(sym_a, sym_b, returns_by_symbol, as_of, lookback, threshold) -> bool:
    ra, rb = returns_by_symbol.get(sym_a), returns_by_symbol.get(sym_b)
    if ra is None or rb is None:
        return False
    window_a = ra[ra.index <= as_of].tail(lookback)
    window_b = rb[rb.index <= as_of].tail(lookback)
    aligned = pd.concat([window_a, window_b], axis=1, join="inner").dropna()
    if len(aligned) < max(10, lookback * 0.5):
        return False
    corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
    return bool(corr is not None and corr == corr and corr >= threshold)


def run_backtest(
    symbols: list,
    data_by_symbol: dict,
    start=None,
    end=None,
    capital: float = None,
    risk_pct: float = None,
    max_trades_per_month: int = None,
    max_trades_per_stock_per_month: int = None,
    correlation_control: bool = None,
) -> BacktestResult:
    capital = capital if capital is not None else config.ACCOUNT_CAPITAL
    risk_pct = risk_pct if risk_pct is not None else config.RISK_PER_TRADE_PERCENT
    max_trades_per_month = (
        max_trades_per_month if max_trades_per_month is not None else config.MAX_TRADES_PER_MONTH
    )
    max_trades_per_stock_per_month = (
        max_trades_per_stock_per_month
        if max_trades_per_stock_per_month is not None
        else config.MAX_TRADES_PER_STOCK_PER_MONTH
    )
    correlation_control = (
        correlation_control if correlation_control is not None else config.CORRELATION_CONTROL_ENABLED
    )

    date_set = set()
    for d in data_by_symbol.values():
        daily = d.get("1D", pd.DataFrame())
        if not daily.empty:
            date_set.update(daily.index)
    all_dates = sorted(date_set)

    if not all_dates:
        return BacktestResult(
            trades=[], metrics=compute_metrics([], capital), signals_log=[],
            equity_curve=pd.Series(dtype=float), data_source_report={},
        )

    tz = all_dates[0].tz
    if start is not None:
        start_ts = pd.Timestamp(start)
        start_ts = start_ts.tz_localize(tz) if start_ts.tzinfo is None else start_ts.tz_convert(tz)
        all_dates = [d for d in all_dates if d >= start_ts]
    if end is not None:
        end_ts = pd.Timestamp(end)
        end_ts = end_ts.tz_localize(tz) if end_ts.tzinfo is None else end_ts.tz_convert(tz)
        all_dates = [d for d in all_dates if d <= end_ts]

    returns_by_symbol = {
        sym: _daily_returns(d["1D"]) for sym, d in data_by_symbol.items() if not d.get("1D", pd.DataFrame()).empty
    }

    open_positions: dict[str, pd.Timestamp] = {}
    trades_this_month: dict[str, int] = {}
    stock_trades_this_month: dict[tuple, int] = {}
    closed_trades: list[ClosedTrade] = []
    signals_log: list[SignalResult] = []

    for as_of in all_dates:
        month_key = f"{as_of.year:04d}-{as_of.month:02d}"
        trades_this_month.setdefault(month_key, 0)

        for sym in list(open_positions.keys()):
            if open_positions[sym] <= as_of:
                del open_positions[sym]

        candidates: list[SignalResult] = []
        for symbol in symbols:
            if symbol in open_positions:
                continue
            stock_key = (symbol, month_key)
            if stock_trades_this_month.get(stock_key, 0) >= max_trades_per_stock_per_month:
                continue
            data = data_by_symbol.get(symbol)
            if not data:
                continue
            result = evaluate_symbol(
                symbol, data, as_of,
                intraday_meta={"source": config.INTRADAY_DATA_SOURCE, "available_from": config.INTRADAY_HISTORY_AVAILABLE_FROM},
                capital=capital, risk_pct=risk_pct,
            )
            signals_log.append(result)
            if result.decision == "TRADE":
                candidates.append(result)

        candidates.sort(key=lambda r: r.score.total, reverse=True)

        accepted: list[SignalResult] = []
        for cand in candidates:
            if trades_this_month[month_key] >= max_trades_per_month:
                break
            if correlation_control and any(
                _is_correlated(
                    cand.symbol, acc.symbol, returns_by_symbol, as_of,
                    config.CORRELATION_LOOKBACK_DAYS, config.CORRELATION_THRESHOLD,
                )
                for acc in accepted
            ):
                continue
            accepted.append(cand)
            trades_this_month[month_key] += 1
            key = (cand.symbol, month_key)
            stock_trades_this_month[key] = stock_trades_this_month.get(key, 0) + 1

        for cand in accepted:
            setup = cand.setup
            daily_df = data_by_symbol[cand.symbol]["1D"]
            trade = run_trade_lifecycle(
                symbol=cand.symbol,
                entry_time=as_of,
                entry_price=setup.entry,
                stop_loss=setup.stop_loss,
                target=setup.target,
                quantity=setup.quantity,
                daily_df=daily_df,
                grade=cand.score.grade,
                score=cand.score.total,
            )
            closed_trades.append(trade)
            open_positions[cand.symbol] = trade.exit_time
            logger.info(
                "TRADE %s entry=%.2f sl=%.2f tp=%.2f grade=%s exit=%s@%.2f (%s)",
                cand.symbol, setup.entry, setup.stop_loss, setup.target, cand.score.grade,
                trade.exit_time, trade.exit_price, trade.exit_reason,
            )

    months_covered = max(1, len(trades_this_month))
    metrics = compute_metrics(closed_trades, capital, months_covered=months_covered)
    equity = compute_equity_curve(closed_trades, capital)

    data_source_report = {
        sym: {
            "1D_range": (
                (str(d["1D"].index.min()), str(d["1D"].index.max())) if not d.get("1D", pd.DataFrame()).empty else None
            ),
            "4H_range": (
                (str(d["4H"].index.min()), str(d["4H"].index.max())) if not d.get("4H", pd.DataFrame()).empty else None
            ),
            "1H_range": (
                (str(d["1H"].index.min()), str(d["1H"].index.max())) if not d.get("1H", pd.DataFrame()).empty else None
            ),
            "intraday_source": config.INTRADAY_DATA_SOURCE,
            "intraday_available_from": config.INTRADAY_HISTORY_AVAILABLE_FROM,
        }
        for sym, d in data_by_symbol.items()
    }

    return BacktestResult(
        trades=closed_trades, metrics=metrics, signals_log=signals_log,
        equity_curve=equity, data_source_report=data_source_report,
    )
