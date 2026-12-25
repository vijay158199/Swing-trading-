"""Runs the four rounds of a debate over one frozen snapshot.

Round 1 runs both analysts at the same time, unseen by each other. Rounds 2
and 3 run in a fixed order, because each depends on the one before. Round 4
is the Decision Maker.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.debate import decision as decision_maker
from nifty_swing_bot.debate import specialists as desk
from nifty_swing_bot.debate.agents import (
    BEARISH, BULLISH, MAX_CHALLENGES, AgentError, AgentRole, Engine, make_engine,
)
from nifty_swing_bot.debate.evidence import build_snapshot
from nifty_swing_bot.debate.market_data import UpstoxMarketData, resolve
from nifty_swing_bot.debate.models import (
    AgentReport, DebateResult, Exchange, RejectedClaim, Snapshot,
)
from nifty_swing_bot.debate.store import RunStore
from nifty_swing_bot.debate.validation import check_statement, text_problems, validate


def engine_from(store: RunStore) -> Engine:
    """The engine chosen on the Agent Settings page, else in .env, else rules."""
    chosen = store.settings()
    return make_engine(chosen["engine"], chosen["model"], chosen["effort"])


class Orchestrator:
    def __init__(self, engine: Engine | None = None, provider=None, store: RunStore | None = None,
                 max_attempts: int = 2, timeout: float = 240.0):
        self.store = store or RunStore()
        self.engine = engine or engine_from(self.store)
        self.provider = provider or UpstoxMarketData()
        self.max_attempts = max_attempts
        self.timeout = timeout

    async def run(self, symbol: str, exchange: str = "NSE", as_of: pd.Timestamp | None = None,
                  intraday: bool = False, capital: float | None = None, risk_pct: float | None = None,
                  on_step: Callable[[str], None] = lambda text: None) -> DebateResult:
        instrument = resolve(symbol, exchange)
        as_of = as_of or pd.Timestamp.now(tz=config.MARKET_TZ)
        run_id = uuid.uuid4().hex
        self.store.start(run_id, instrument.symbol, instrument.exchange, as_of.isoformat(), self.engine.name)
        try:
            result = await self._debate(run_id, instrument, as_of, intraday, capital, risk_pct, on_step)
        except BaseException as exc:
            self.store.finish(run_id, "failed", f"{type(exc).__name__}: {exc}")
            raise
        self.store.finish(run_id, result.status)
        return result

    async def _debate(self, run_id, instrument, as_of, intraday, capital, risk_pct, on_step) -> DebateResult:
        on_step("Collecting candles and computing evidence")
        snapshot = await asyncio.to_thread(build_snapshot, self.provider, instrument, as_of, intraday)
        digest = snapshot.sha256()
        self.store.save_snapshot(run_id, snapshot, digest)
        self.store.log(run_id, "orchestrator", "snapshot_frozen",
                       f"{len(snapshot.evidence)} evidence items, {snapshot.data_status}")

        on_step("Round 1: independent analysis")
        bullish, bearish = await asyncio.gather(
            self._report(run_id, BULLISH, snapshot), self._report(run_id, BEARISH, snapshot))
        reports = {"bullish": bullish, "bearish": bearish}
        errors = [f"{r.agent} failed in round 1." for r in reports.values() if r.status == "failed"]
        plans = {s: plan for s, r in reports.items()
                 if (plan := desk.build_plan(r, snapshot, capital, risk_pct))}
        specialists = [desk.technical(snapshot), desk.liquidity(snapshot), desk.news(snapshot),
                       desk.order_flow(snapshot), desk.risk(snapshot, list(plans.values()))]
        for r in specialists:
            self.store.save_report(run_id, 1, r)

        exchanges: list[Exchange] = []
        if not errors:
            on_step("Round 2: cross-examination")
            for role in (BULLISH, BEARISH):
                exchanges += await self._challenge(run_id, role, snapshot, reports[role.opponent], errors)
            on_step("Round 3: rebuttal")
            for role in (BULLISH, BEARISH):
                await self._answer(run_id, role, snapshot, reports[role.side],
                                   [x for x in exchanges if x.defender == role.side], errors)

        on_step("Round 4: final judgment")
        decision = decision_maker.propose(snapshot, bullish, bearish, specialists, exchanges, plans,
                                          errors, self.engine.name)
        if not errors:
            draft, error, _ = await self._attempt(run_id, "Decision Maker", lambda: self.engine.judge(
                snapshot, bullish, bearish, specialists, exchanges, decision))
            if error:
                errors.append("The Decision Maker failed.")
                decision = decision_maker.propose(snapshot, bullish, bearish, specialists, exchanges, plans,
                                                  errors, self.engine.name)
            elif draft is not None:
                decision = decision_maker.apply_judgment(decision, draft, snapshot)
        self.store.save_record(run_id, 4, "Decision Maker", "ok", asdict(decision))
        self.store.log(run_id, "Decision Maker", "finished", decision.verdict)

        both_failed = all(r.status == "failed" for r in reports.values())
        status = "failed" if both_failed else "partial" if errors else "complete"
        return DebateResult(run_id, status, snapshot, digest, bullish, bearish, specialists, exchanges, decision)

    async def _attempt(self, run_id: str, actor: str, call):
        """Run one agent call with a timeout and retries; returns (value, error, attempts)."""
        error = ""
        for attempt in range(1, self.max_attempts + 1):
            self.store.log(run_id, actor, "started", f"attempt {attempt}")
            try:
                return await asyncio.wait_for(call(), self.timeout), "", attempt
            except asyncio.TimeoutError:
                error, retryable = f"No answer within {self.timeout:g} seconds.", True
            except AgentError as exc:
                error, retryable = str(exc), exc.retryable
            self.store.log(run_id, actor, "error", error)
            if not retryable:
                break
        return None, error, attempt

    async def _report(self, run_id: str, role: AgentRole, snapshot: Snapshot) -> AgentReport:
        started = time.monotonic()
        draft, error, attempts = await self._attempt(
            run_id, role.name, lambda: self.engine.analyse(role, snapshot))
        if error:
            report = AgentReport(agent=role.name, side=role.side, engine=self.engine.name,
                                 status="failed", stance="not_supported", confidence=0,
                                 summary="This agent did not produce a report.", error=error)
        else:
            report = validate(draft, role.name, role.side, self.engine.name, snapshot)
        report.attempts = attempts
        report.duration_ms = round((time.monotonic() - started) * 1000)
        self.store.save_report(run_id, 1, report)
        self.store.log(run_id, role.name, "finished",
                       f"{report.status}: {len(report.claims)} claims kept, {len(report.rejected)} rejected")
        return report

    async def _challenge(self, run_id: str, role: AgentRole, snapshot: Snapshot, opponent: AgentReport,
                         errors: list[str]) -> list[Exchange]:
        drafts, error, _ = await self._attempt(
            run_id, role.name, lambda: self.engine.challenge(role, snapshot, opponent))
        if error:
            errors.append(f"{role.name} failed in round 2.")
            drafts = []
        claims = {c.id: c for c in opponent.claims}
        kept: list[Exchange] = []
        rejected: list[RejectedClaim] = []
        for d in drafts:
            claim = claims.get(d.claim_id)
            if claim is None:
                cited, problems = [], [f"challenges a claim that does not exist: {d.claim_id}"]
            else:
                cited, problems = check_statement(d.text, d.evidence_ids, role.side, snapshot,
                                                  context=claim.evidence, label="challenge")
            if not problems and len(kept) == MAX_CHALLENGES:
                problems = [f"goes over the limit of {MAX_CHALLENGES} challenges"]
            if problems:
                rejected.append(RejectedClaim(d.text, d.evidence_ids, problems))
            else:
                kept.append(Exchange(f"{role.side[:4].upper()}-C{len(kept) + 1}", d.claim_id, role.side,
                                     role.opponent, d.text, cited))
        self.store.save_record(run_id, 2, role.name, "failed" if error else "ok", {
            "challenges": [asdict(x) for x in kept], "rejected": [asdict(r) for r in rejected],
            "error": error or None})
        self.store.log(run_id, role.name, "challenged", f"{len(kept)} kept, {len(rejected)} rejected")
        return kept

    async def _answer(self, run_id: str, role: AgentRole, snapshot: Snapshot, own: AgentReport,
                      challenges: list[Exchange], errors: list[str]) -> None:
        """Fills in each exchange. No valid answer means the challenge is conceded."""
        drafts, error = [], ""
        if challenges:
            drafts, error, _ = await self._attempt(
                run_id, role.name, lambda: self.engine.answer(role, snapshot, own, challenges))
            if error:
                errors.append(f"{role.name} failed in round 3.")
                drafts = []
        given = {}
        for d in drafts:
            given.setdefault(d.challenge_id, d)
        claims = {c.id: c for c in own.claims}
        for x in challenges:
            d = given.get(x.id)
            x.outcome = "conceded"
            if d is None:
                x.answer = "No answer was given, so the point is conceded."
                continue
            context = [*x.challenge_evidence, *claims[x.claim_id].evidence]
            if d.outcome == "defended":
                cited, problems = check_statement(d.text, d.evidence_ids, role.side, snapshot, context, "answer")
                if problems:
                    x.answer = f"The answer was rejected ({'; '.join(problems)}), so the point is conceded."
                else:
                    x.outcome, x.answer, x.answer_evidence = "defended", d.text, cited
            else:
                bad = text_problems(d.text, context, snapshot, "answer")
                x.answer = "The point is conceded." if bad else d.text
        self.store.save_record(run_id, 3, role.name, "failed" if error else "ok", {
            "answers": [asdict(x) for x in challenges], "error": error or None})
        self.store.log(run_id, role.name, "answered",
                       f"{sum(x.outcome == 'defended' for x in challenges)} of {len(challenges)} defended")


def run_debate(symbol: str, exchange: str = "NSE", provider=None, engine: Engine | None = None,
               **kwargs) -> DebateResult:
    """Blocking entry point for the dashboard and scripts."""
    return asyncio.run(Orchestrator(engine, provider).run(symbol, exchange, **kwargs))
