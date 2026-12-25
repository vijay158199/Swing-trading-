"""The five specialists. They take no side and add no opinion.

Each one selects the evidence in its field, sums it up and names what it
could not check. Risk builds the trade plan that the Decision Maker tests.
"""

from __future__ import annotations

from nifty_swing_bot import config
from nifty_swing_bot.debate.agents import weigh
from nifty_swing_bot.debate.models import (
    AgentReport, EntryZone, Evidence, Snapshot, SpecialistReport, TradePlan,
)
from nifty_swing_bot.strategy.signal_engine import calculate_position_size

LEAN_SHARE = 0.6
TECHNICAL = {"trend", "structure_break", "ema", "rsi", "macd", "vwap", "premium_discount", "fibonacci"}
LIQUIDITY = {"liquidity_sweep", "liquidity_pool", "liquidity_target"}
HIGH_VIX_PERCENTILE = 80
HIGH_ATR_PCT = 3.0
MIN_STOP_ATR = 3.0  # chosen on 2012 to 2018 prices; tighter stops were hit by normal movement


def _lean(items: list[Evidence], weights: dict[str, float]) -> str:
    bull, bear = (sum(weights[e.id] for e in items if e.side == s) for s in ("bullish", "bearish"))
    if not bull + bear:
        return "neutral"
    share = bull / (bull + bear)
    return "bullish" if share >= LEAN_SHARE else "bearish" if share <= 1 - LEAN_SHARE else "neutral"


def _missing(snapshot: Snapshot, *categories: str) -> list[str]:
    return [u.reason for u in snapshot.unavailable if u.category in categories]


def _counts(items: list[Evidence]) -> str:
    n = {s: sum(e.side == s for e in items) for s in ("bullish", "bearish")}
    return f"{n['bullish']} bullish and {n['bearish']} bearish findings"


def technical(snapshot: Snapshot) -> SpecialistReport:
    items = [e for e in snapshot.evidence if e.category in TECHNICAL]
    lean = _lean(items, weigh(snapshot))
    return SpecialistReport("Technical Analyst", "ok", lean,
                            f"Technical lean is {lean}: {_counts(items)}.", items,
                            _missing(snapshot, "intraday"))


def liquidity(snapshot: Snapshot) -> SpecialistReport:
    items = [e for e in snapshot.evidence if e.category in LIQUIDITY]
    lean = _lean(items, weigh(snapshot))
    sweeps = [e for e in items if e.category == "liquidity_sweep"]
    return SpecialistReport("Liquidity Analyst", "ok", lean,
                            f"Liquidity lean is {lean}, from {len(sweeps)} recent sweeps.", items,
                            ["Trendline liquidity is not measured."])


def news(snapshot: Snapshot) -> SpecialistReport:
    return SpecialistReport("News and Fundamental Analyst", "unavailable", "none",
                            "No news or fundamentals were checked.", [],
                            _missing(snapshot, "news", "fundamentals", "fii_dii", "bulk_block_deals"))


def order_flow(snapshot: Snapshot) -> SpecialistReport:
    items = [e for e in snapshot.evidence if e.category == "volume"]
    missing = _missing(snapshot, "delivery", "market_depth", "open_interest")
    if not items:
        return SpecialistReport("Order Flow Analyst", "unavailable", "none",
                                "No order-flow data was checked.", [], missing)
    return SpecialistReport("Order Flow Analyst", "partial", "none",
                            "Only total traded volume is available, which is not order flow.", items, missing)


def build_plan(report: AgentReport, snapshot: Snapshot, capital: float | None = None,
               risk_pct: float | None = None) -> TradePlan | None:
    """Levels for one side, all taken from evidence. None when there is no verified entry zone."""
    zone: EntryZone | None = report.entry
    atr = next((e.data["atr"] for e in snapshot.evidence if e.category == "volatility"), None)
    if zone is None or atr is None:
        return None
    long = report.side == "bullish"
    last = snapshot.last_price
    retested = snapshot.by_id()[zone.evidence_id].data["retested_at"] is not None
    triggered = retested and (last > zone.high if long else last < zone.low)
    # Once triggered, the price on offer is the last close, not the zone.
    entry = last if triggered else (zone.low + zone.high) / 2
    buffer = config.SL_BUFFER_ATR * atr
    room = MIN_STOP_ATR * atr
    stop = min(zone.low - buffer, entry - room) if long else max(zone.high + buffer, entry + room)

    wanted = "BSL" if long else "SSL"
    levels = sorted({e.data["level"] for e in snapshot.evidence
                     if e.category == "liquidity_target" and e.data["pool_side"] == wanted
                     and (e.data["level"] > entry if long else e.data["level"] < entry)}, reverse=not long)
    risk = abs(entry - stop)
    targets: list[float] = []
    for level in levels:  # pools too near to pay for the risk are skipped; close neighbours are one target
        if abs(level - entry) >= config.MIN_RISK_REWARD * risk and (
                not targets or abs(level - targets[-1]) >= atr / 4):
            targets.append(level)
    quantity, risk_amount = calculate_position_size(
        capital if capital is not None else config.ACCOUNT_CAPITAL,
        risk_pct if risk_pct is not None else config.RISK_PER_TRADE_PERCENT, entry, stop)
    return TradePlan(
        side=report.side, zone=zone, triggered=triggered, entry=round(entry, 2), stop_loss=round(stop, 2),
        target_1=targets[0] if targets else None, target_2=targets[1] if len(targets) > 1 else None,
        distance_atr=round(abs(last - entry) / atr, 2),
        risk_reward=round(abs(targets[0] - entry) / risk, 2) if targets else None,
        quantity=None if snapshot.instrument.is_index else quantity, risk_amount=round(risk_amount, 2),
        invalidation=f"A daily close {'below' if long else 'above'} {stop:,.2f}.",
    )


def risk_warnings(snapshot: Snapshot, plan: TradePlan | None) -> list[str]:
    warnings = []
    for e in snapshot.evidence:
        if e.category == "market_risk" and e.data["percentile"] >= HIGH_VIX_PERCENTILE:
            warnings.append(f"Market-wide risk is high. {e.statement}")
        if e.category == "volatility" and e.data["atr_pct"] >= HIGH_ATR_PCT:
            warnings.append(f"The price is volatile. {e.statement}")
        if plan and e.category == "market_context" and e.side not in (plan.side, "neutral"):
            warnings.append(f"The wider market points the other way. {e.statement}")
    if plan and plan.quantity == 0:
        warnings.append("The risk budget does not cover one share at this stop-loss.")
    return warnings


def risk(snapshot: Snapshot, plans: list[TradePlan]) -> SpecialistReport:
    items = [e for e in snapshot.evidence if e.category in ("volatility", "market_risk", "market_context")]
    parts = [
        f"{p.side.capitalize()} plan: entry {p.entry:,.2f}, stop {p.stop_loss:,.2f}, "
        + (f"target {p.target_1:,.2f}, risk/reward 1:{p.risk_reward:.2f}." if p.target_1 else "no verified target.")
        for p in plans]
    warnings = risk_warnings(snapshot, None)
    return SpecialistReport("Risk Management Analyst", "ok", "none",
                            " ".join(parts + warnings) or "Neither side has a verified entry, so there is no plan.",
                            items, _missing(snapshot, "market_risk", "market_context"))
