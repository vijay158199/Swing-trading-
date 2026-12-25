"""Runs round 1: one frozen snapshot, two agents that cannot see each other.

The verdict belongs to the later Decision Maker, so this module never
produces BUY or SELL.
"""

from __future__ import annotations

import asyncio
import time
import uuid

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.debate.agents import BEARISH, BULLISH, AgentError, AgentRole, Engine, make_engine
from nifty_swing_bot.debate.evidence import build_snapshot
from nifty_swing_bot.debate.market_data import UpstoxMarketData, resolve
from nifty_swing_bot.debate.models import AgentReport, RoundOneResult, Snapshot
from nifty_swing_bot.debate.store import RunStore
from nifty_swing_bot.debate.validation import validate


class Orchestrator:
    def __init__(self, engine: Engine | None = None, provider=None, store: RunStore | None = None,
                 max_attempts: int = 2, timeout: float = 240.0):
        self.engine = engine or make_engine()
        self.provider = provider or UpstoxMarketData()
        self.store = store or RunStore()
        self.max_attempts = max_attempts
        self.timeout = timeout

    async def run_round_one(self, symbol: str, exchange: str = "NSE",
                            as_of: pd.Timestamp | None = None, intraday: bool = False) -> RoundOneResult:
        instrument = resolve(symbol, exchange)
        as_of = as_of or pd.Timestamp.now(tz=config.MARKET_TZ)
        run_id = uuid.uuid4().hex
        self.store.start(run_id, instrument.symbol, instrument.exchange, as_of.isoformat(), self.engine.name)

        try:
            snapshot = await asyncio.to_thread(build_snapshot, self.provider, instrument, as_of, intraday)
            digest = snapshot.sha256()
            self.store.save_snapshot(run_id, snapshot, digest)
            self.store.log(run_id, "orchestrator", "snapshot_frozen",
                           f"{len(snapshot.evidence)} evidence items, {snapshot.data_status}")

            bullish, bearish = await asyncio.gather(
                self._run_agent(run_id, BULLISH, snapshot), self._run_agent(run_id, BEARISH, snapshot))
        except BaseException as exc:
            self.store.finish(run_id, "failed", f"{type(exc).__name__}: {exc}")
            raise

        n_failed = sum(r.status == "failed" for r in (bullish, bearish))
        status = {0: "complete", 1: "partial", 2: "failed"}[n_failed]
        self.store.finish(run_id, status)
        return RoundOneResult(run_id, status, snapshot, digest, bullish, bearish)

    async def _run_agent(self, run_id: str, role: AgentRole, snapshot: Snapshot) -> AgentReport:
        started = time.monotonic()
        error = ""
        attempt = 0
        report = None
        while attempt < self.max_attempts:
            attempt += 1
            self.store.log(run_id, role.name, "started", f"attempt {attempt}")
            try:
                draft = await asyncio.wait_for(self.engine.analyse(role, snapshot), self.timeout)
            except asyncio.TimeoutError:
                error, retryable = f"No answer within {self.timeout:g} seconds.", True
            except AgentError as exc:
                error, retryable = str(exc), exc.retryable
            else:
                report = validate(draft, role.name, role.side, self.engine.name, snapshot)
                break
            self.store.log(run_id, role.name, "error", error)
            if not retryable:
                break

        if report is None:
            report = AgentReport(agent=role.name, side=role.side, engine=self.engine.name,
                                 status="failed", stance="not_supported", confidence=0,
                                 summary="This agent did not produce a report.", error=error)
        report.attempts = attempt
        report.duration_ms = round((time.monotonic() - started) * 1000)
        self.store.save_report(run_id, 1, report)
        self.store.log(run_id, role.name, "finished",
                       f"{report.status}: {len(report.claims)} claims kept, {len(report.rejected)} rejected")
        return report


def run_round_one(symbol: str, exchange: str = "NSE", **kwargs) -> RoundOneResult:
    """Blocking entry point for the dashboard and scripts."""
    return asyncio.run(Orchestrator().run_round_one(symbol, exchange, **kwargs))
