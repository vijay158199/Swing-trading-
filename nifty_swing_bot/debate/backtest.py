"""Replays the debate day by day and measures what its BUY and SELL verdicts did next.

A debate runs after each close and sees nothing later. A trade enters at the
next session's open, because the close that produced the verdict can no
longer be bought. It leaves at the stop, at target 1, or after 60 sessions.
If one candle touches both levels, the stop counts.

Run every seed symbol:  python -m nifty_swing_bot.debate.backtest --years 3
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import random
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.backtest.execution import run_trade_lifecycle
from nifty_swing_bot.debate import market_data
from nifty_swing_bot.debate.agents import RulesEngine
from nifty_swing_bot.debate.evidence import DAILY_HISTORY_DAYS, completed_daily, is_price_jump, reflect
from nifty_swing_bot.debate.models import MarketDataError
from nifty_swing_bot.debate.orchestrator import Orchestrator
from nifty_swing_bot.debate.store import NullStore, RunStore

MAX_HOLDING = 60
# Round trip, in percent of the entry price: 0.2 for securities transaction tax
# on a delivery trade, the rest for other charges and slippage.
COST_PCT = 0.30
RANDOM_ENTRIES = 50
AFTER_CLOSE = pd.Timedelta(hours=16)


@dataclass
class Outcome:
    status: str                 # "closed", "open", "skipped" or "void"
    detail: str
    entry_at: str | None = None
    entry: float | None = None
    exit_at: str | None = None
    exit: float | None = None
    gross_r: float | None = None
    net_r: float | None = None


def simulate(side: str, stop: float, target: float, planned_risk: float, forward: pd.DataFrame,
             cost_pct: float = COST_PCT) -> Outcome:
    """Follow one trade through `forward`, whose first candle is the entry session.

    R is measured against the risk planned the evening before, because that is
    what sets the quantity.
    """
    if forward.empty:
        return Outcome("open", "The next session has not finished.")
    if side == "bearish":
        frame, pivot = reflect(forward)
        stop, target = pivot - stop, pivot - target
    else:
        frame, pivot = forward, None

    def price(p: float) -> float:
        return round(p if pivot is None else pivot - p, 2)

    at = frame.index[0]
    entry = float(frame["open"].iloc[0])
    if not stop < entry < target:
        return Outcome("skipped", "The open was already past the stop or the target.", at.isoformat(), price(entry))
    trade = run_trade_lifecycle("", at - pd.Timedelta(1, "ns"), entry, stop, target, 1, frame,
                                max_holding_bars=MAX_HOLDING)
    held = forward[forward.index <= trade.exit_time]
    if is_price_jump(held).any():
        return Outcome("void", "An unadjusted corporate action falls inside the trade.", at.isoformat(), price(entry))
    if trade.exit_reason == "TIME_EXIT" and len(frame) < MAX_HOLDING:
        return Outcome("open", "Neither level has been reached yet.", at.isoformat(), price(entry))
    gross = (trade.exit_price - entry) / planned_risk
    cost = cost_pct / 100 * price(entry) / planned_risk
    return Outcome("closed", {"STOP_HIT": "Stop", "TARGET_HIT": "Target", "TIME_EXIT": "Time limit"}[trade.exit_reason],
                   at.isoformat(), price(entry), trade.exit_time.isoformat(), price(trade.exit_price),
                   round(gross, 4), round(gross - cost, 4))


class CachedMarketData:
    """Fetches each instrument once for the whole period, then serves slices of it."""

    def __init__(self, provider, start: dt.date, end: dt.date):
        self.provider = provider
        self.start, self.end = start - dt.timedelta(days=DAILY_HISTORY_DAYS), end
        self._daily: dict[str, pd.DataFrame] = {}
        self._holidays: dict[str, set[dt.date]] = {}

    def daily(self, instrument, start: dt.date, end: dt.date) -> pd.DataFrame:
        if instrument.key not in self._daily:
            self._daily[instrument.key] = self.provider.daily(instrument, self.start, self.end)
        df = self._daily[instrument.key]
        return df.loc[pd.Timestamp(start, tz=df.index.tz):pd.Timestamp(end, tz=df.index.tz)]

    def minutes(self, *args, **kwargs) -> pd.DataFrame:
        return self.provider.minutes(*args, **kwargs)

    def holidays(self, exchange: str) -> set[dt.date]:
        if exchange not in self._holidays:
            self._holidays[exchange] = self.provider.holidays(exchange)
        return self._holidays[exchange]


def _random_baseline(symbol: str, trades: list[dict], daily: pd.DataFrame, start: dt.date,
                     cost_pct: float) -> None:
    """Average result of the same side, stop and target distances entered on random dates."""
    rng = random.Random(symbol)
    first = daily.index.searchsorted(pd.Timestamp(start, tz=daily.index.tz))
    last = max(first + 1, len(daily) - MAX_HOLDING)  # leave room for every trade to finish
    for t in trades:
        results = []
        for _ in range(RANDOM_ENTRIES if t["status"] == "closed" else 0):
            i = rng.randrange(first, last)
            forward = daily.iloc[i:i + MAX_HOLDING]
            scale = float(forward["open"].iloc[0]) / t["entry"]
            o = simulate(t["side"], t["stop_loss"] * scale, t["target"] * scale, t["planned_risk"] * scale,
                         forward, cost_pct)
            if o.status == "closed":
                results.append(o.net_r)
        t["random_r"] = round(float(np.mean(results)), 4) if results else None


def replay(symbol: str, exchange: str, start: dt.date, end: dt.date, provider=None,
           cost_pct: float = COST_PCT, on_day: Callable[[float], None] = lambda share: None) -> dict:
    """Debate one symbol after every close from `start` to `end`, one open trade at a time."""
    provider = CachedMarketData(provider or market_data.UpstoxMarketData(), start, end)
    instrument = market_data.resolve(symbol, exchange)
    daily = completed_daily(provider.daily(instrument, start - dt.timedelta(days=DAILY_HISTORY_DAYS), end),
                            pd.Timestamp.now(tz=config.MARKET_TZ))
    orchestrator = Orchestrator(RulesEngine(), provider, NullStore())
    days = daily.index[daily.index >= pd.Timestamp(start, tz=daily.index.tz)]
    verdicts, failed_gates, skipped_days = Counter(), Counter(), Counter()
    trades: list[dict] = []
    busy_until = None
    for n, day in enumerate(days):
        on_day((n + 1) / len(days))
        if busy_until is not None and day < busy_until:
            continue
        try:
            d = asyncio.run(orchestrator.run(symbol, exchange, day + AFTER_CLOSE)).decision
        except MarketDataError:
            skipped_days["Too little price history"] += 1
            continue
        verdicts[d.verdict] += 1
        failed_gates.update(g.name for g in d.gates if not g.passed)
        if d.verdict not in ("BUY", "SELL"):
            continue
        p = d.plan
        risk = abs(p.entry - p.stop_loss)
        outcome = simulate(d.side, p.stop_loss, p.target_1, risk, daily[daily.index > day], cost_pct)
        trades.append({"symbol": instrument.symbol, "exchange": instrument.exchange, "side": d.side,
                       "signal_at": day.isoformat(), "confidence": d.confidence, "stop_loss": p.stop_loss,
                       "target": p.target_1, "planned_risk": risk, "planned_rr": p.risk_reward,
                       **asdict(outcome)})
        if outcome.status == "open":
            break
        if outcome.exit_at:
            busy_until = pd.Timestamp(outcome.exit_at)
    _random_baseline(symbol, trades, daily, start, cost_pct)
    return {"symbol": instrument.symbol, "verdicts": dict(verdicts), "failed_gates": dict(failed_gates),
            "days_without_debate": dict(skipped_days), "trades": trades}


def _group(trades: list[dict]) -> dict:
    r = np.array([t["net_r"] for t in trades])
    wins, losses = r[r > 0].sum(), -r[r <= 0].sum()
    baseline = [t["random_r"] for t in trades if t["random_r"] is not None]
    return {"trades": len(r), "win_rate": round(float((r > 0).mean() * 100), 1),
            "average_r": round(float(r.mean()), 3), "total_r": round(float(r.sum()), 2),
            "profit_factor": round(float(wins / losses), 2) if losses else None,
            "random_average_r": round(float(np.mean(baseline)), 3) if baseline else None}


def _interval(trades: list[dict]) -> list[float] | None:
    """95% range for the average R. Whole months are resampled, since trades cluster in market moves."""
    months: dict[str, list[float]] = {}
    for t in trades:
        months.setdefault(t["entry_at"][:7], []).append(t["net_r"])
    if len(months) < 6:
        return None
    blocks = [np.array(v) for v in months.values()]
    sums, sizes = np.array([b.sum() for b in blocks]), np.array([len(b) for b in blocks])
    picks = np.random.default_rng(0).integers(0, len(blocks), (5000, len(blocks)))
    means = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return [round(float(q), 3) for q in np.percentile(means, [2.5, 97.5])]


def summarise(results: list[dict]) -> dict:
    """Headline numbers. Every figure is net of costs and in R, the planned risk per trade."""
    everything = [t for r in results for t in r["trades"]]
    closed = sorted((t for t in everything if t["status"] == "closed"), key=lambda t: t["exit_at"])
    total = {k: dict(sum((Counter(r[k]) for r in results), Counter()))
             for k in ("verdicts", "failed_gates", "days_without_debate")}
    out = {**total, "symbols": len(results), "other_signals": dict(
        Counter(t["status"] for t in everything if t["status"] != "closed"))}
    if not closed:
        return {**out, "overall": None}
    curve = np.cumsum([t["net_r"] for t in closed])
    peak = np.maximum.accumulate(np.r_[0, curve])[1:]
    return {
        **out,
        "overall": {**_group(closed), "average_r_95": _interval(closed),
                    "gross_average_r": round(float(np.mean([t["gross_r"] for t in closed])), 3),
                    "max_drawdown_r": round(float((peak - curve).max()), 2)},
        "by_side": {name: _group(g) for name, s in (("BUY", "bullish"), ("SELL", "bearish"))
                    if (g := [t for t in closed if t["side"] == s])},
        "by_year": {y: _group([t for t in closed if t["entry_at"][:4] == y])
                    for y in sorted({t["entry_at"][:4] for t in closed})},
        "by_exit": dict(Counter(t["detail"] for t in closed)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=float, default=3)
    parser.add_argument("--symbols", nargs="*", help="default: every seed symbol and index")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    symbols = args.symbols or [*market_data.INDICES, *market_data.seed_symbols()]
    end = pd.Timestamp.now(tz=config.MARKET_TZ).date()
    start = end - dt.timedelta(days=round(365.25 * args.years))
    results, errors = [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(replay, s, "NSE", start, end): s for s in symbols}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                results.append(job.result())
                print(f"{n}/{len(jobs)} {jobs[job]} {results[-1]['verdicts']}", flush=True)
            except Exception as exc:  # noqa: BLE001 - one bad symbol must not lose the others
                errors[jobs[job]] = f"{type(exc).__name__}: {exc}"
                print(f"{n}/{len(jobs)} {jobs[job]} FAILED {errors[jobs[job]]}", flush=True)
    summary = {**summarise(results), "errors": errors}
    run_id = RunStore().save_backtest(start, end, symbols, COST_PCT, summary,
                                      [t for r in results for t in r["trades"]])
    print(f"Saved as {run_id}\n{summary}")


if __name__ == "__main__":
    main()
