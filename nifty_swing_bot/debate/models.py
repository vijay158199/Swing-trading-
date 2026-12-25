"""Data contracts shared by every part of the debate engine.

Evidence is written only by code, from provider data. Agents refer to
evidence by id; they never supply a price, a source or a timestamp.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Side = Literal["bullish", "bearish", "neutral"]
Confidence = Literal["low", "medium", "high"]


class InstrumentError(ValueError):
    """The symbol cannot be mapped to a provider instrument."""


class MarketDataError(RuntimeError):
    """The provider did not return usable data."""


@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    exchange: str
    key: str
    is_index: bool = False


@dataclass
class Evidence:
    id: str
    category: str
    side: Side
    timeframe: str
    statement: str
    data: dict[str, Any]
    source: str
    observed_at: str            # the candle the fact comes from
    kind: Literal["market_data", "computed"]  # raw provider value, or a rule applied to it


@dataclass
class Unavailable:
    category: str
    reason: str


@dataclass
class Snapshot:
    """Everything an agent is allowed to know, frozen before any agent runs."""

    instrument: Instrument
    as_of: str
    fetched_at: str
    last_price: float
    last_price_at: str
    data_status: Literal["current", "stale"]
    delay_label: str
    evidence: list[Evidence]
    unavailable: list[Unavailable]
    notes: list[str]
    candles: dict[str, list[list]]  # raw input, kept so a run can be audited

    def by_id(self) -> dict[str, Evidence]:
        return {e.id: e for e in self.evidence}

    def as_dict(self) -> dict:
        return asdict(self)

    def sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(self.as_dict(), sort_keys=True, default=str).encode()
        ).hexdigest()


@dataclass
class Claim:
    text: str
    evidence_ids: list[str]
    confidence: Confidence
    counterargument: str


@dataclass
class DraftReport:
    """What an agent returns, before validation."""

    stance: Literal["supported", "weak", "not_supported"]
    summary: str
    claims: list[Claim]
    confidence: int
    entry_evidence_id: str | None
    entry_condition: str | None
    invalidation: str | None
    admissions: list[str]


@dataclass
class ValidatedClaim:
    """A claim that passed validation, with its proof attached by code."""

    text: str
    confidence: Confidence
    counterargument: str
    evidence: list[Evidence]
    id: str = ""                # BULL-1, BEAR-2; how the later rounds refer to it


@dataclass
class RejectedClaim:
    text: str
    evidence_ids: list[str]
    reasons: list[str]


@dataclass
class EntryZone:
    low: float
    high: float
    evidence_id: str
    timeframe: str


@dataclass
class AgentReport:
    agent: str
    side: Side
    engine: str
    status: Literal["ok", "no_supported_claims", "failed"]
    stance: str
    summary: str
    confidence: int
    claims: list[ValidatedClaim] = field(default_factory=list)
    rejected: list[RejectedClaim] = field(default_factory=list)
    entry: EntryZone | None = None      # None is shown as NO ENTRY
    entry_condition: str | None = None
    invalidation: str | None = None
    admissions: list[str] = field(default_factory=list)
    error: str | None = None
    attempts: int = 1
    duration_ms: int = 0


@dataclass
class DraftChallenge:
    claim_id: str
    text: str
    evidence_ids: list[str]


@dataclass
class DraftAnswer:
    challenge_id: str
    outcome: Literal["defended", "conceded"]
    text: str
    evidence_ids: list[str]


@dataclass
class DraftJudgment:
    verdict: str
    confidence: int
    explanation: str


@dataclass
class Exchange:
    """One challenge from round 2 and its answer from round 3."""

    id: str
    claim_id: str
    challenger: str
    defender: str
    challenge: str
    challenge_evidence: list[Evidence]
    outcome: Literal["open", "defended", "conceded"] = "open"
    answer: str = ""
    answer_evidence: list[Evidence] = field(default_factory=list)


@dataclass
class SpecialistReport:
    agent: str
    status: Literal["ok", "partial", "unavailable"]
    lean: Literal["bullish", "bearish", "neutral", "none"]
    summary: str
    findings: list[Evidence]
    missing: list[str]


@dataclass
class TradePlan:
    side: Side
    zone: EntryZone
    triggered: bool             # price returned to the zone and a later candle left it
    entry: float
    distance_atr: float         # from the last close to the entry, in daily ATRs
    stop_loss: float
    target_1: float | None
    target_2: float | None
    risk_reward: float | None   # to target 1
    quantity: int | None        # None for an index, which cannot be bought directly
    risk_amount: float
    invalidation: str


@dataclass
class Gate:
    name: str
    passed: bool
    detail: str


@dataclass
class Decision:
    verdict: Literal["BUY", "SELL", "WAIT", "NO TRADE"]
    side: Side
    confidence: int
    market_trend: str
    plan: TradePlan | None      # None is shown as NO ENTRY
    gates: list[Gate]
    explanation: str
    strongest_bullish: str | None
    strongest_bearish: str | None
    successfully_challenged: list[str]
    unresolved_risks: list[str]
    engine: str


@dataclass
class DebateResult:
    run_id: str
    status: Literal["complete", "partial", "failed"]
    snapshot: Snapshot
    snapshot_sha256: str
    bullish: AgentReport
    bearish: AgentReport
    specialists: list[SpecialistReport]
    exchanges: list[Exchange]
    decision: Decision

    def as_dict(self) -> dict:
        return asdict(self)
