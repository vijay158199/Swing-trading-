"""The Final Decision Maker.

Coded gates decide what is allowed. An AI judge, when one is used, may only
make the verdict more cautious, so no agent can argue past missing data, a
missing entry or a poor risk/reward.
"""

from __future__ import annotations

from nifty_swing_bot import config
from nifty_swing_bot.debate.agents import SUPPORTED_SHARE, weigh
from nifty_swing_bot.debate.models import (
    AgentReport, Decision, DraftJudgment, Exchange, Gate, Snapshot, SpecialistReport, TradePlan,
    ValidatedClaim,
)
from nifty_swing_bot.debate.specialists import risk_warnings
from nifty_swing_bot.debate.validation import text_problems

CAUTION = {"BUY": 0, "SELL": 0, "WAIT": 1, "NO TRADE": 2}
# News, depth and FII/DII can overturn a price-only case, so confidence is capped without them.
MAX_CONFIDENCE_PRICE_ONLY = 70
MAX_ENTRY_DISTANCE_ATR = 3.0
# Selling short lost money under every rule set tried on 2012 to 2018 prices.
TRADED_SIDES = ("bullish",)


def surviving(report: AgentReport, exchanges: list[Exchange]) -> list[ValidatedClaim]:
    lost = {x.claim_id for x in exchanges if x.outcome != "defended"}
    return [c for c in report.claims if c.id not in lost]


def _strength(claims: list[ValidatedClaim], side: str, weights: dict[str, float]) -> float:
    """Weight of the distinct evidence on `side` that still stands."""
    return sum(weights[i] for i in {e.id for c in claims for e in c.evidence if e.side == side})


def _strongest(claims: list[ValidatedClaim], weights: dict[str, float]) -> ValidatedClaim | None:
    return max(claims, key=lambda c: sum(weights[e.id] for e in c.evidence), default=None)


def _trend(snapshot: Snapshot) -> str:
    trends = {e.timeframe: e.data["trend"] for e in snapshot.evidence if e.category == "trend"}
    return ", ".join(f"{name} {trends.get(tf, 'unknown')}" for tf, name in (("1W", "weekly"), ("1D", "daily")))


def propose(snapshot: Snapshot, bullish: AgentReport, bearish: AgentReport,
            specialists: list[SpecialistReport], exchanges: list[Exchange],
            plans: dict[str, TradePlan], debate_errors: list[str], engine: str) -> Decision:
    weights = weigh(snapshot)
    reports = {"bullish": bullish, "bearish": bearish}
    standing = {s: surviving(r, exchanges) for s, r in reports.items()}
    strength = {s: _strength(standing[s], s, weights) for s in reports}
    total = sum(strength.values())
    side = max(strength, key=strength.get)
    share = strength[side] / total if total else 0.0
    supported = share >= SUPPORTED_SHARE
    opposite = "bearish" if side == "bullish" else "bullish"
    plan = plans.get(side)
    leans = {r.agent: r.lean for r in specialists}
    opening = _strongest(reports[side].claims, weights)

    gates = [
        Gate("Prices are current", snapshot.data_status == "current",
             f"Latest candle {snapshot.last_price_at[:10]}, {snapshot.data_status}."),
        Gate("Every round finished", not debate_errors, " ".join(debate_errors) or "Both agents took part in every round."),
        Gate("One side is clearly stronger", supported,
             f"After the debate, the {side} side holds {share:.0%} of the weighted evidence; "
             f"{SUPPORTED_SHARE:.0%} is needed."),
        Gate("Its strongest argument survived", opening is not None and opening in standing[side],
             f"{opening.id} was {'defended or unchallenged' if opening in standing[side] else 'conceded'}."
             if opening else "It made no accepted claim."),
        Gate("Technical and liquidity evidence do not oppose it",
             opposite not in (leans["Technical Analyst"], leans["Liquidity Analyst"]),
             f"Technical: {leans['Technical Analyst']}. Liquidity: {leans['Liquidity Analyst']}."),
        Gate("The entry is verified", plan is not None,
             f"Zone {plan.zone.evidence_id}." if plan else f"No verified {side} entry zone."),
    ]
    gates.append(Gate("This side is one the rules trade", side in TRADED_SIDES,
                      "Buying is the only side traded, although no edge is proven for it yet." if side in TRADED_SIDES else
                      "Selling short lost money in tests on 2012 to 2018 prices, so a bearish case means stay out."))
    if not snapshot.instrument.is_index:
        strength = next((e for e in snapshot.evidence if e.category == "relative_strength"), None)
        gates.append(Gate("The stock is stronger than the NIFTY 50" if side == "bullish" else
                          "The stock is weaker than the NIFTY 50",
                          strength is not None and strength.side == side,
                          strength.statement if strength else "There is less than a year of matching prices."))
    if plan:
        gates.append(Gate("The entry is within reach", plan.distance_atr <= MAX_ENTRY_DISTANCE_ATR,
                          f"{plan.distance_atr:g} ATR from the last close; the limit is "
                          f"{MAX_ENTRY_DISTANCE_ATR:g}."))
        enough = plan.risk_reward is not None and plan.risk_reward >= config.MIN_RISK_REWARD
        gates.append(Gate(
            f"Risk/reward is at least 1:{config.MIN_RISK_REWARD:g}", enough,
            f"1:{plan.risk_reward:.2f} to target 1." if plan.risk_reward is not None else "No liquidity pool is far enough away to pay for the risk."))

    if not all(g.passed for g in gates):
        verdict = "NO TRADE"
    elif not plan.triggered:
        verdict = "WAIT"
    else:
        verdict = "BUY" if side == "bullish" else "SELL"

    claims = {c.id: c for r in reports.values() for c in r.claims}
    unresolved = [f"{x.claim_id}: {x.challenge}" for x in exchanges
                  if x.outcome == "defended" and x.claim_id in {c.id for c in standing[side]}]
    unresolved += [c.text for c in standing[opposite][:2]]
    unresolved += risk_warnings(snapshot, plan)
    if any(r.status == "unavailable" for r in specialists):
        unresolved.append("News, results and institutional activity were not checked.")

    failed = [g for g in gates if not g.passed]
    if verdict == "NO TRADE":
        why = "NO TRADE because these checks failed: " + "; ".join(
            f"{g.name.lower()} ({g.detail.rstrip('.')})" for g in failed) + "."
    elif verdict == "WAIT":
        why = (f"The {side} case passed every check, but price has not returned to the entry zone and "
               "closed back out of it.")
    else:
        why = f"The {side} case passed every check and the entry condition was met."
    if verdict == "SELL" and not snapshot.instrument.is_index:
        why += " In India a short held overnight needs futures or options; a delivery holder can read SELL as exit."

    best = {s: _strongest(standing[s] or reports[s].claims, weights) for s in reports}
    return Decision(
        verdict=verdict, side=side if supported else "neutral",
        confidence=min(MAX_CONFIDENCE_PRICE_ONLY, round(share * 100)) if supported else 0,
        market_trend=_trend(snapshot), plan=plan if verdict != "NO TRADE" else None, gates=gates,
        explanation=why,
        strongest_bullish=best["bullish"].text if best["bullish"] else None,
        strongest_bearish=best["bearish"].text if best["bearish"] else None,
        successfully_challenged=[f"{x.claim_id}: {claims[x.claim_id].text}" for x in exchanges
                                 if x.outcome != "defended"],
        unresolved_risks=unresolved, engine=engine,
    )


def apply_judgment(decision: Decision, draft: DraftJudgment, snapshot: Snapshot) -> Decision:
    """Accept the judge's verdict only if it is at least as cautious as the coded one."""
    if draft.verdict not in CAUTION:
        decision.unresolved_risks.append("The judge returned an unknown verdict, which was ignored.")
        return decision
    changed = draft.verdict != decision.verdict
    if changed and CAUTION[draft.verdict] > CAUTION[decision.verdict]:
        decision.verdict = draft.verdict
        decision.gates.append(Gate("The judge agrees", False, f"The judge chose {draft.verdict}."))
        if draft.verdict == "NO TRADE":
            decision.plan = None
    elif changed:
        decision.unresolved_risks.append(
            f"The judge preferred {draft.verdict}, which the coded checks do not allow.")
    decision.confidence = max(0, min(decision.confidence, draft.confidence))

    plan_numbers = decision.plan and [decision.plan.entry, decision.plan.stop_loss, decision.plan.target_1,
                                      decision.plan.target_2, decision.plan.risk_reward]
    problems = text_problems(draft.explanation, snapshot.evidence, snapshot, "explanation",
                             extra=[n for n in plan_numbers or [] if n is not None])
    if not problems and not (changed and draft.verdict != decision.verdict):
        decision.explanation = draft.explanation
    elif changed and draft.verdict == decision.verdict:
        decision.explanation = f"The judge chose {draft.verdict}, but its explanation failed the evidence check."
    return decision
