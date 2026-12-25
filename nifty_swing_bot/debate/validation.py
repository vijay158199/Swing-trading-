"""Checks an agent's draft against the snapshot and attaches the proof.

A claim survives only if every evidence id exists, at least one item supports
the agent's side, every number it states is in the evidence it cites, and it
does not lean on data that nobody supplied. Source, timestamp and timeframe
are copied from the evidence, so an agent cannot misstate them.
"""

from __future__ import annotations

import re

from nifty_swing_bot.debate.models import (
    AgentReport, Claim, DraftReport, EntryZone, Evidence, RejectedClaim, Snapshot, ValidatedClaim,
)

ZONE_CATEGORIES = {"order_block", "fvg"}
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
TOLERANCE = 0.0005  # allows 1,228.8 for 1,228.80 and rounding to the rupee on large prices

TOPIC_PATTERNS = {
    "news": r"\bnews\b|\bheadlines?\b|\bannounce(?:d|ments?)\b",
    "fundamentals": r"\bearnings\b|\brevenue\b|\bquarterly results?\b|\bP/E\b|\bprofit growth\b",
    "delivery": r"\bdelivery (?:percentage|volume|data)\b|\bdelivery %",
    "market_depth": r"\border flow\b|\bmarket depth\b|\bbid[/ -]ask\b|\border book\b|\bvolume delta\b",
    "open_interest": r"\bopen interest\b|\bOI\b|\bput[- ]call\b|\boption chain\b",
    "fii_dii": r"\bFIIs?\b|\bDIIs?\b|\binstitution(?:s|al)?\b",
    "bulk_block_deals": r"\b(?:bulk|block) deals?\b",
}


def _numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in NUMBER.findall(text)]


def _known_numbers(items: list[Evidence]) -> list[float]:
    known = []
    for e in items:
        known += _numbers(e.statement)
        known += [abs(float(v)) for v in e.data.values()
                  if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return known


def unsupported_numbers(text: str, items: list[Evidence], extra: list[float] = ()) -> list[float]:
    known = [*_known_numbers(items), *extra]
    return [n for n in _numbers(text)
            if not any(abs(n - k) <= max(abs(k) * TOLERANCE, 0.005) for k in known)]


def unavailable_topics(text: str, snapshot: Snapshot) -> list[str]:
    missing = {u.category for u in snapshot.unavailable}
    return [topic for topic, pattern in TOPIC_PATTERNS.items()
            if topic in missing and re.search(pattern, text, re.IGNORECASE)]


def text_problems(text: str, items: list[Evidence], snapshot: Snapshot, label: str,
                  extra: list[float] = ()) -> list[str]:
    """`extra` holds computed figures, such as a stop-loss, that are not evidence but may be quoted."""
    problems = []
    numbers = unsupported_numbers(text, items, extra)
    if numbers:
        problems.append(f"{label} states numbers that are not in the evidence: "
                        + ", ".join(f"{n:g}" for n in numbers))
    topics = unavailable_topics(text, snapshot)
    if topics:
        problems.append(f"{label} relies on unavailable data: {', '.join(topics)}")
    return problems


def check_statement(text: str, evidence_ids: list[str], side: str, snapshot: Snapshot,
                    context: list[Evidence] = (), label: str = "claim") -> tuple[list[Evidence], list[str]]:
    """`context` is evidence the text may quote without citing, such as the claim it answers."""
    index = snapshot.by_id()
    unknown = [i for i in evidence_ids if i not in index]
    if not evidence_ids:
        return [], ["cites no evidence"]
    if unknown:
        return [], [f"cites evidence that does not exist: {', '.join(unknown)}"]
    cited = [index[i] for i in evidence_ids]
    problems = [] if any(e.side == side for e in cited) else [f"cites no {side} evidence"]
    return cited, problems + text_problems(text, [*cited, *context], snapshot, label)


def check_claim(claim: Claim, side: str, snapshot: Snapshot) -> tuple[list[Evidence], list[str]]:
    cited, problems = check_statement(claim.text, claim.evidence_ids, side, snapshot)
    if not cited:
        return cited, problems
    if not claim.counterargument.strip():
        problems.append("has no counterargument")
    else:
        problems += text_problems(claim.counterargument, snapshot.evidence, snapshot, "counterargument")
    return cited, problems


def _entry_zone(draft: DraftReport, side: str, snapshot: Snapshot,
                admissions: list[str]) -> EntryZone | None:
    if draft.entry_evidence_id is None:
        return None
    ev = snapshot.by_id().get(draft.entry_evidence_id)
    if ev is None or ev.category not in ZONE_CATEGORIES or ev.side != side or ev.timeframe == "15m":
        admissions.append("The proposed entry was removed: it is not a verified "
                          f"daily or weekly {side} order block or fair value gap.")
        return None
    return EntryZone(ev.data["low"], ev.data["high"], ev.id, ev.timeframe)


def validate(draft: DraftReport, agent: str, side: str, engine: str,
             snapshot: Snapshot) -> AgentReport:
    accepted, rejected = [], []
    for claim in draft.claims:
        cited, problems = check_claim(claim, side, snapshot)
        if problems:
            rejected.append(RejectedClaim(claim.text, claim.evidence_ids, problems))
        else:
            accepted.append(ValidatedClaim(claim.text, claim.confidence, claim.counterargument, cited,
                                           id=f"{side[:4].upper()}-{len(accepted) + 1}"))

    admissions = []
    for text in draft.admissions:
        # An admission may name a missing data type; it may not invent a number.
        if unsupported_numbers(text, snapshot.evidence):
            rejected.append(RejectedClaim(text, [], ["admission states numbers that are not in the evidence"]))
        else:
            admissions.append(text)

    def clean(text: str | None, label: str) -> str | None:
        if not text:
            return None
        problems = text_problems(text, snapshot.evidence, snapshot, label)
        if problems:
            rejected.append(RejectedClaim(text, [], problems))
            return None
        return text

    summary = clean(draft.summary, "summary") or "The agent's summary failed validation and was removed."
    entry = entry_condition = invalidation = None
    confidence, stance = max(0, min(100, draft.confidence)), draft.stance
    if accepted:
        entry = _entry_zone(draft, side, snapshot, admissions)
        invalidation = clean(draft.invalidation, "invalidation")
        if entry:
            entry_condition = clean(draft.entry_condition, "entry condition")
        # Rejected claims were part of what the agent's confidence rested on.
        kept = len(accepted) / (len(accepted) + sum(bool(r.evidence_ids) for r in rejected))
        confidence = round(confidence * kept)
    else:
        confidence, stance = 0, "not_supported"

    return AgentReport(
        agent=agent, side=side, engine=engine,
        status="ok" if accepted else "no_supported_claims",
        stance=stance, summary=summary, confidence=confidence, claims=accepted, rejected=rejected,
        entry=entry, entry_condition=entry_condition, invalidation=invalidation, admissions=admissions,
    )
