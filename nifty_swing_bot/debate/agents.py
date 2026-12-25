"""The Bullish and Bearish analysts, and the two engines that can run them.

`rules` ranks the evidence with fixed weights and needs no key. `claude` asks
a Claude model to argue the case. Both return the same draft and go through
the same validation.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Protocol

from nifty_swing_bot.debate.models import Claim, DraftReport, Evidence, Snapshot
from nifty_swing_bot.debate.validation import ZONE_CATEGORIES


@dataclass(frozen=True)
class AgentRole:
    name: str
    side: str
    opponent: str
    brief: str


BULLISH = AgentRole("Bullish Analyst", "bullish", "bearish", """\
Your job is the case for higher prices: bullish market structure, bullish BOS and CHOCH, bullish
order blocks and fair value gaps, sell-side liquidity sweeps, signs of accumulation in volume, and
a bullish entry zone.""")

BEARISH = AgentRole("Bearish Analyst", "bearish", "bullish", """\
Your job is the case for lower prices: bearish market structure, bearish BOS and CHOCH, bearish
order blocks and fair value gaps, buy-side liquidity sweeps, signs of distribution in volume, and
a bearish entry zone.""")


class AgentError(RuntimeError):
    """The engine produced no usable report. `retryable` says if a second try can help."""

    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class Engine(Protocol):
    name: str

    async def analyse(self, role: AgentRole, snapshot: Snapshot) -> DraftReport: ...


# ------------------------------------------------------------------ rules
TIMEFRAME_WEIGHT = {"1W": 3.0, "1D": 2.0, "15m": 1.0}
CATEGORY_WEIGHT = {
    "trend": 3.0, "structure_break": 3.0, "liquidity_sweep": 2.0, "market_context": 2.0,
    "ema": 1.5, "volume": 1.5, "premium_discount": 1.0, "order_block": 0.5, "fvg": 0.5,
}
MAX_CLAIMS = 6
MAX_CONFIDENCE = 85
SUPPORTED_SHARE, WEAK_SHARE = 0.55, 0.35
SUPERSEDED = 0.25


def weigh(snapshot: Snapshot) -> dict[str, float]:
    """Weight per evidence id. A structure break counts little once the other side broke later."""
    latest = {}
    for e in snapshot.evidence:
        if e.category == "structure_break":
            latest[e.timeframe] = max(latest.get(e.timeframe, ""), e.observed_at)
    weights = {}
    for e in snapshot.evidence:
        weight = CATEGORY_WEIGHT.get(e.category, 0.0) * TIMEFRAME_WEIGHT[e.timeframe]
        if e.category == "structure_break" and e.observed_at < latest[e.timeframe]:
            weight *= SUPERSEDED
        if e.data.get("displacement"):
            weight *= 1.25
        weights[e.id] = weight
    return weights


class RulesEngine:
    name = "rules"

    async def analyse(self, role: AgentRole, snapshot: Snapshot) -> DraftReport:
        weights = weigh(snapshot)

        def ranked(side: str) -> list[Evidence]:
            return sorted((e for e in snapshot.evidence if e.side == side and weights[e.id]),
                          key=lambda e: -weights[e.id])

        own, against = ranked(role.side), ranked(role.opponent)
        own_total = sum(weights[e.id] for e in own)
        total = own_total + sum(weights[e.id] for e in against)
        share = own_total / total if total else 0.0
        stance = ("supported" if share >= SUPPORTED_SHARE else
                  "weak" if share >= WEAK_SHARE else "not_supported")

        def counter(e: Evidence) -> str:
            same = [o for o in against if o.timeframe == e.timeframe]
            best = (same or against)[:1]
            return best[0].statement if best else f"No {role.opponent} evidence was found in this snapshot."

        def level(e: Evidence) -> str:
            return "high" if weights[e.id] >= 6 else "medium" if weights[e.id] >= 3 else "low"

        claims = [Claim(e.statement, [e.id], level(e), counter(e)) for e in own[:MAX_CLAIMS]]
        admissions = []
        if stance != "supported":
            balance = "more" if share < 0.5 else "nearly as much"
            admissions.append(f"The evidence does not clearly support a {role.side} view: the "
                              f"{role.opponent} evidence carries {balance} weight.")
        if snapshot.data_status == "stale":
            admissions.append("The latest candle is older than the last trading session.")

        zone = None
        if stance == "supported":
            last = snapshot.last_price
            zones = [e for e in own if e.category in ZONE_CATEGORIES and e.timeframe != "15m"]
            zone = min(zones, key=lambda e: abs((e.data["low"] + e.data["high"]) / 2 - last), default=None)
        if zone is None:
            admissions.append("There is no verified entry in this snapshot.")

        condition = invalidation = None
        if zone:
            edge = zone.data["low"] if role.side == "bullish" else zone.data["high"]
            away = "above" if role.side == "bullish" else "below"
            beyond = "below" if role.side == "bullish" else "above"
            condition = (f"Price trades into the zone {zone.data['low']:,.2f} to "
                         f"{zone.data['high']:,.2f} and a later candle closes back {away} it.")
            invalidation = f"A daily close {beyond} {edge:,.2f}."

        strongest = f" Strongest point: {own[0].statement}" if own else ""
        return DraftReport(
            stance=stance,
            summary=f"The {role.side} case is {stance.replace('_', ' ')} by the evidence.{strongest}",
            claims=claims, confidence=min(MAX_CONFIDENCE, round(share * 100)),
            entry_evidence_id=zone.id if zone else None, entry_condition=condition,
            invalidation=invalidation, admissions=admissions,
        )


# ----------------------------------------------------------------- Claude
SYSTEM = """\
You are the {name} on an Indian equity research desk. {brief}

You work alone. A {opponent} analyst is studying the same snapshot, and a decision maker will compare
both reports. You have not seen the other report.

The snapshot in the user message is everything that is known. It was computed from exchange candles.
- Cite evidence ids for every claim, including at least one {side} item. Claims that cite nothing are discarded.
- Copy numbers exactly from the evidence you cite. A claim with any other number is discarded, so do not
  calculate new levels, percentages or ratios.
- The "unavailable" list names data that nobody supplied. Do not argue from it, and do not infer who is
  buying or selling: volume here is total traded volume.
- For each claim, state the best counterargument from the snapshot.
- Set entry_evidence_id to a {side} order block or fair value gap, or null when the case is not good
  enough to enter. Null is a normal answer.
- Say in admissions where the evidence does not support your side. If the {side} case is poor, set the
  stance to weak or not_supported.
- confidence is 0 to 100: how well the evidence supports a {side} trade, not how strongly you argue."""

REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["stance", "summary", "claims", "confidence", "entry_evidence_id",
                 "entry_condition", "invalidation", "admissions"],
    "properties": {
        "stance": {"type": "string", "enum": ["supported", "weak", "not_supported"]},
        "summary": {"type": "string"},
        "claims": {"type": "array", "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["text", "evidence_ids", "confidence", "counterargument"],
            "properties": {
                "text": {"type": "string"},
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "counterargument": {"type": "string"},
            },
        }},
        "confidence": {"type": "integer"},
        "entry_evidence_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "entry_condition": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "invalidation": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "admissions": {"type": "array", "items": {"type": "string"}},
    },
}


def snapshot_prompt(snapshot: Snapshot) -> str:
    """The same text for both agents; raw candles stay out because the evidence summarises them."""
    return json.dumps({
        "instrument": asdict(snapshot.instrument), "as_of": snapshot.as_of,
        "last_price": snapshot.last_price, "last_price_at": snapshot.last_price_at,
        "data_status": snapshot.data_status, "delay": snapshot.delay_label,
        "notes": snapshot.notes, "evidence": [asdict(e) for e in snapshot.evidence],
        "unavailable": [asdict(u) for u in snapshot.unavailable],
    }, indent=1)


def parse_draft(text: str) -> DraftReport:
    try:
        raw = json.loads(text)
        return DraftReport(**{**raw, "claims": [Claim(**c) for c in raw["claims"]]})
    except (ValueError, TypeError, KeyError) as exc:
        raise AgentError(f"The model's report did not match the schema: {exc}") from exc


class ClaudeEngine:
    def __init__(self, model: str | None = None, effort: str | None = None, client=None):
        import anthropic

        self.model = model or os.environ.get("DEBATE_MODEL", "claude-opus-5-6")
        self.effort = effort or os.environ.get("DEBATE_EFFORT", "medium")
        self.client = client or anthropic.AsyncAnthropic()
        self.name = f"claude:{self.model}"

    async def analyse(self, role: AgentRole, snapshot: Snapshot) -> DraftReport:
        import anthropic

        try:
            async with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=32000,
                system=SYSTEM.format(name=role.name, brief=role.brief, side=role.side,
                                     opponent=role.opponent),
                messages=[{"role": "user", "content": snapshot_prompt(snapshot)}],
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": REPORT_SCHEMA}},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                message = await stream.get_final_message()
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise AgentError("Claude rejected the credentials.", retryable=False) from exc
        except (anthropic.BadRequestError, anthropic.NotFoundError) as exc:
            raise AgentError(f"Claude rejected the request: {exc.message}", retryable=False) from exc
        except anthropic.APIStatusError as exc:
            raise AgentError(f"Claude API error (HTTP {exc.status_code}).") from exc
        except anthropic.APIConnectionError as exc:
            raise AgentError("Could not reach the Claude API.") from exc

        if message.stop_reason != "end_turn":
            raise AgentError(f"The model stopped early: {message.stop_reason}",
                             retryable=message.stop_reason != "refusal")
        return parse_draft("".join(b.text for b in message.content if b.type == "text"))


def make_engine(name: str | None = None) -> Engine:
    name = name or os.environ.get("DEBATE_ENGINE", "rules")
    if name == "rules":
        return RulesEngine()
    if name == "claude":
        return ClaudeEngine()
    raise ValueError(f"Unknown DEBATE_ENGINE {name!r}; use 'rules' or 'claude'.")
