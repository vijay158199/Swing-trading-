"""
Section 33/34: live monitor.

Pipeline: SCAN -> LIQUIDITY -> SSL SWEEP -> DISPLACEMENT -> MSS/CHOCH ->
FVG/OB -> 1H CONFIRMATION -> GAP CHECK -> RR CHECK -> SCORE -> SIGNAL.

Reuses `strategy.signal_engine.evaluate_symbol` verbatim (Section 27/47:
same engine for live and backtest) with `as_of` pinned to the latest
available daily bar for each symbol.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.strategy import gaps as gaps_mod
from nifty_swing_bot.strategy.signal_engine import SignalResult, evaluate_symbol
from nifty_swing_bot.utils import get_logger

logger = get_logger(__name__)


@dataclass
class LiveWatchState:
    symbol: str
    state: str
    result: SignalResult
    as_of: pd.Timestamp
    gap: gaps_mod.GapInfo | None


def gap_status_display(gap: gaps_mod.GapInfo | None) -> dict:
    """Section 34's dashboard gap block."""
    if gap is None:
        return {"gap_pct": None, "direction": "NONE", "classification": "NORMAL", "status": "OK"}
    status = "OK" if gap.classification in ("NORMAL", "SMALL") else "WAIT FOR CONFIRMATION"
    return {
        "gap_pct": round(gap.gap_pct, 2),
        "direction": f"GAP {gap.direction}" if gap.direction != "NONE" else "NONE",
        "classification": gap.classification,
        "status": status,
    }


class LiveMonitor:
    """Stateful scanner: call `scan()` on each refresh (Streamlit rerun /
    scheduled poll); results are kept per-symbol so the dashboard can show
    the whole NIFTY 50 pipeline state at once."""

    def __init__(self, capital: float = None, risk_pct: float = None):
        self.capital = capital if capital is not None else config.ACCOUNT_CAPITAL
        self.risk_pct = risk_pct if risk_pct is not None else config.RISK_PER_TRADE_PERCENT
        self.watch: dict[str, LiveWatchState] = {}

    def _compute_gap(self, daily_df: pd.DataFrame) -> gaps_mod.GapInfo | None:
        if len(daily_df) < 2:
            return None
        prev_close = float(daily_df["close"].iloc[-2])
        today_open = float(daily_df["open"].iloc[-1])
        return gaps_mod.compute_gap(prev_close, today_open)

    def scan_symbol(self, symbol: str, data: dict) -> LiveWatchState | None:
        daily = data.get("1D", pd.DataFrame())
        if daily.empty:
            return None
        as_of = daily.index[-1]
        gap = self._compute_gap(daily)
        result = evaluate_symbol(
            symbol, data, as_of,
            intraday_meta={"source": config.INTRADAY_DATA_SOURCE, "available_from": config.INTRADAY_HISTORY_AVAILABLE_FROM},
            capital=self.capital, risk_pct=self.risk_pct,
        )
        state = LiveWatchState(symbol=symbol, state=result.state, result=result, as_of=as_of, gap=gap)
        self.watch[symbol] = state
        return state

    def scan(self, symbols: list, data_by_symbol: dict) -> dict:
        for symbol in symbols:
            data = data_by_symbol.get(symbol)
            if not data:
                continue
            try:
                self.scan_symbol(symbol, data)
            except Exception:  # noqa: BLE001
                logger.exception("Live scan failed for %s", symbol)
        return self.watch

    def top_setups(self, only_live_eligible: bool = True) -> list:
        eligible = [
            w for w in self.watch.values()
            if w.result.decision == "TRADE" and (not only_live_eligible or w.result.is_a_plus_or_a)
        ]
        eligible.sort(key=lambda w: w.result.score.total, reverse=True)
        return eligible

    def watchlist(self) -> list:
        return [w for w in self.watch.values() if w.result.decision == "WATCHLIST"]

    def no_trade(self) -> list:
        return [w for w in self.watch.values() if w.result.decision == "NO_TRADE"]
