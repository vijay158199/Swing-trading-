"""The agent debate, from evidence to verdict.

Prices here are synthetic, because exchange data must not be republished in a
public repository. test_debate_live.py runs the same code on real prices.
"""

import asyncio
import datetime as dt
import json

import httpx2
import numpy as np
import pandas as pd
import pytest

from nifty_swing_bot.debate import market_data
from nifty_swing_bot.debate.agents import (
    BEARISH, BULLISH, AgentError, ClaudeEngine, RulesEngine, parse_draft, snapshot_prompt,
)
from nifty_swing_bot.debate.evidence import _Builder, _relative_strength, build_snapshot, reflect
from nifty_swing_bot.debate.models import (
    Claim, DraftAnswer, DraftChallenge, DraftJudgment, DraftReport, Evidence, InstrumentError, MarketDataError,
    Snapshot, Unavailable,
)
from nifty_swing_bot.debate.orchestrator import Orchestrator
from nifty_swing_bot.debate.specialists import build_plan
from nifty_swing_bot.debate.store import RunStore
from nifty_swing_bot.debate.validation import validate

TZ = "Asia/Kolkata"
AS_OF = pd.Timestamp("2026-06-30 16:00", tz=TZ)


def series(drifts, noise=0.008, seed=3, end="2026-06-30"):
    """Daily candles whose drift changes in equal segments."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=500, tz=TZ)
    drift = np.repeat(drifts, len(idx) // len(drifts))
    close = 1000 * np.exp(np.cumsum(drift + rng.normal(0, noise, len(idx))))
    open_ = np.r_[1000, close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, noise, len(idx)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, noise, len(idx)))
    volume = np.where(close > open_, 1e6 * (1 + 40 * drift), 1e6 * (1 - 40 * drift))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


UP, DOWN = series([0.004]), series([-0.004])


class FakeProvider:
    def __init__(self, daily, nifty=None, holidays=()):
        self.frames = {"NIFTY": daily if nifty is None else nifty}
        self.default = daily
        self._holidays = set(holidays)

    def daily(self, instrument, start, end):
        return self.frames.get(instrument.symbol, self.default).copy()

    def holidays(self, exchange):
        return self._holidays


def snap(daily, as_of=AS_OF, **kw):
    return build_snapshot(FakeProvider(daily, **kw), market_data.resolve("RELIANCE"), as_of)


def rules(role, snapshot):
    draft = asyncio.run(RulesEngine().analyse(role, snapshot))
    return validate(draft, role.name, role.side, "rules", snapshot)


def orchestrator(tmp_path, engine, provider=None, **kw):
    return Orchestrator(engine, provider or FakeProvider(UP), RunStore(tmp_path / "t.db"), **kw)


# ---------------------------------------------------------------- scenarios
def test_bullish_market():
    s = snap(UP)
    bull, bear = rules(BULLISH, s), rules(BEARISH, s)
    assert bull.stance == "supported" and bull.confidence > bear.confidence
    assert bear.stance == "not_supported" and bear.entry is None and bear.admissions


def test_bearish_market():
    s = snap(DOWN)
    bull, bear = rules(BULLISH, s), rules(BEARISH, s)
    assert bear.stance == "supported" and bear.confidence > bull.confidence
    assert bull.stance == "not_supported" and bull.entry is None and bull.admissions


def test_conflicting_market_supports_neither_side():
    s = snap(UP)
    for e in s.evidence:  # same weight on each side
        e.side = "neutral"
    trend = next(e for e in s.evidence if e.category == "trend" and e.timeframe == "1D")
    ema = next(e for e in s.evidence if e.category == "market_context")
    trend.side, trend.category = "bullish", "trend"
    ema.side, ema.category = "bearish", "trend"
    for role in (BULLISH, BEARISH):
        report = rules(role, s)
        assert (report.stance, report.confidence, report.entry) == ("weak", 50, None)


def test_insufficient_history_is_refused():
    with pytest.raises(MarketDataError, match="completed daily candles"):
        snap(UP.iloc[-30:])


# ------------------------------------------------------------ time and data
def test_unfinished_candles_are_not_used():
    during = snap(UP, as_of=pd.Timestamp("2026-06-30 12:00", tz=TZ))
    assert during.last_price_at.startswith("2026-06-29") and during.data_status == "current"
    assert during.candles["1W"][-1][0].startswith("2026-06-26")
    after = snap(UP)
    assert after.last_price_at.startswith("2026-06-30")


def test_no_evidence_comes_from_after_the_analysis_time():
    as_of = pd.Timestamp("2026-03-10 16:00", tz=TZ)
    s = snap(UP, as_of=as_of)
    assert all(pd.Timestamp(e.observed_at) <= as_of for e in s.evidence)
    truncated = snap(UP[UP.index <= as_of], as_of=as_of)
    assert [e.statement for e in truncated.evidence] == [e.statement for e in s.evidence]


def test_old_candles_are_labelled_stale():
    s = snap(UP.iloc[:-3])
    assert s.data_status == "stale" and any("was expected" in n for n in s.notes)


def test_last_completed_session_skips_holidays_and_weekends():
    holidays = {dt.date(2026, 12, 25)}
    at = lambda t: market_data.last_completed_session(pd.Timestamp(t, tz=TZ), holidays)  # noqa: E731
    assert at("2026-12-25 18:00") == at("2026-12-27 10:00") == dt.date(2026, 12, 24)
    assert at("2026-12-24 15:29") == dt.date(2026, 12, 23)
    assert at("2026-12-24 15:30") == dt.date(2026, 12, 24)


def test_bearish_zones_mirror_bullish_zones():
    mirrored, _ = reflect(UP)
    up, down = snap(UP), snap(mirrored)
    zones = lambda s, side: sorted(round(e.data["high"] - e.data["low"], 1) for e in s.evidence  # noqa: E731
                                   if e.side == side and e.category in ("order_block", "fvg"))
    assert zones(up, "bullish") and zones(up, "bullish") == zones(down, "bearish")


def test_symbols():
    assert market_data.resolve("bank nifty").key == "NSE_INDEX|Nifty Bank"
    assert market_data.resolve("RELIANCE", "BSE").key == "BSE_EQ|INE002A01018"
    for bad in (("NOTASTOCK", "NSE"), ("RELIANCE", "MCX")):
        with pytest.raises(InstrumentError):
            market_data.resolve(*bad)


# --------------------------------------------------------------- validation
def draft(text, ids, counter="The trend could reverse.", **kw):
    base = dict(stance="supported", summary="Summary.", claims=[Claim(text, ids, "high", counter)],
                confidence=80, entry_evidence_id=None, entry_condition=None, invalidation=None, admissions=[])
    return DraftReport(**{**base, **kw})


def check(d, s):
    return validate(d, "Bullish Analyst", "bullish", "test", s)


@pytest.mark.parametrize("text, ids, counter, reason", [
    ("Up.", [], "x", "cites no evidence"),
    ("Up.", ["D-FAKE-9"], "x", "does not exist"),
    ("Up.", ["D-CLOSE-1"], "x", "no bullish evidence"),
    ("Breakout targets 98,765.", ["D-EMA-1"], "x", "98765"),
    ("FII buying confirms the trend.", ["D-EMA-1"], "x", "fii_dii"),
    ("Order flow is strong.", ["D-EMA-1"], "x", "market_depth"),
    ("Positive news supports this.", ["D-EMA-1"], "x", "news"),
    ("Up.", ["D-EMA-1"], " ", "no counterargument"),
    ("Up.", ["D-EMA-1"], "It fell to 12,345.", "12345"),
])
def test_unsupported_claims_are_rejected(text, ids, counter, reason):
    report = check(draft(text, ids, counter), snap(UP))
    assert report.status == "no_supported_claims" and report.confidence == 0
    assert report.stance == "not_supported" and reason in report.rejected[0].reasons[0]


def test_accepted_claim_carries_source_and_time():
    s = snap(UP)
    level = s.by_id()["D-EMA-1"].data["ema20"]
    claim = check(draft(f"The 20-day average is {level:,.1f}.", ["D-EMA-1"]), s).claims[0]
    assert claim.evidence[0].source == market_data.SOURCE and claim.evidence[0].observed_at


def test_entry_bounds_come_from_evidence():
    s = snap(UP)
    zone = next(e for e in s.evidence if e.category == "fvg" and e.side == "bullish")
    ok = check(draft("Up.", ["D-EMA-1"], entry_evidence_id=zone.id), s)
    assert (ok.entry.low, ok.entry.high) == (zone.data["low"], zone.data["high"])
    for bad in ("D-EMA-1", "NOPE"):
        report = check(draft("Up.", ["D-EMA-1"], entry_evidence_id=bad), s)
        assert report.entry is None and report.admissions


# ------------------------------------------------------------- orchestrator
class ScriptedEngine:
    name = "scripted"

    def __init__(self, behaviour):
        self.behaviour, self.calls = behaviour, []

    async def analyse(self, role, snapshot):
        self.calls.append(role.side)
        return await self.behaviour(role, snapshot, self.calls.count(role.side))

    challenge, answer, judge = RulesEngine.challenge, RulesEngine.answer, RulesEngine.judge


def test_agents_run_at_the_same_time_and_the_run_can_be_audited(tmp_path):
    both_started = asyncio.Event()
    waiting = []

    async def rendezvous(role, snapshot, attempt):
        waiting.append(role.side)
        if len(waiting) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), 1)  # fails if the agents run in turn
        return await RulesEngine().analyse(role, snapshot)

    o = orchestrator(tmp_path, ScriptedEngine(rendezvous))
    result = asyncio.run(o.run("RELIANCE", as_of=AS_OF))
    saved = o.store.load(result.run_id)
    assert result.status == saved["status"] == "complete"
    assert saved["snapshot"] == json.loads(json.dumps(result.snapshot.as_dict()))
    assert saved["snapshot_sha256"] == result.snapshot.sha256()
    rounds = {n: {r["agent"] for r in saved["reports"] if r["round"] == n} for n in (1, 2, 3, 4)}
    assert len(rounds[1]) == 7 and rounds[4] == {"Decision Maker"}
    assert rounds[2] == rounds[3] == {"Bullish Analyst", "Bearish Analyst"}


def test_one_agent_failing_leaves_a_partial_run(tmp_path):
    async def flaky(role, snapshot, attempt):
        if role is BEARISH or attempt == 1:
            raise AgentError("overloaded")
        return await RulesEngine().analyse(role, snapshot)

    result = asyncio.run(orchestrator(tmp_path, ScriptedEngine(flaky)).run("RELIANCE", as_of=AS_OF))
    assert result.status == "partial"
    assert (result.bullish.status, result.bullish.attempts) == ("ok", 2)
    assert (result.bearish.status, result.bearish.error, result.bearish.claims) == ("failed", "overloaded", [])
    assert result.decision.verdict == "NO TRADE" and result.exchanges == []


def test_permanent_errors_are_not_retried_and_slow_agents_time_out(tmp_path):
    async def behave(role, snapshot, attempt):
        if role is BULLISH:
            raise AgentError("bad key", retryable=False)
        await asyncio.sleep(5)

    o = orchestrator(tmp_path, ScriptedEngine(behave), timeout=0.05)
    result = asyncio.run(o.run("RELIANCE", as_of=AS_OF))
    assert result.status == "failed" and result.bullish.attempts == 1
    assert result.bearish.attempts == 2 and "No answer" in result.bearish.error


def test_missing_market_data_is_recorded_as_a_failed_run(tmp_path):
    o = orchestrator(tmp_path, RulesEngine(), FakeProvider(UP.iloc[-10:]))
    with pytest.raises(MarketDataError):
        asyncio.run(o.run("RELIANCE", as_of=AS_OF))
    run = o.store.load(o.store.recent()[0]["run_id"])
    assert run["status"] == "failed" and run["snapshot"] is None and "candles" in run["error"]


# ------------------------------------------------------------ rounds 2 to 4
def world(evidence, last=100.0, stale=False):
    """A hand-written snapshot, so that each verdict can be reached on purpose."""
    items = [Evidence(id=i, category=c, side=side, timeframe=tf, statement=f"{i} {side} {c}.", data=data,
                      source="test", observed_at=at, kind="computed") for i, c, side, tf, data, at in evidence]
    items += [Evidence("D-ATR-1", "volatility", "neutral", "1D", "ATR.", {"atr": 2.0, "atr_pct": 2.0}, "test", D, "computed"),
              Evidence("D-TARGET-1", "liquidity_target", "neutral", "1D", "T.", {"level": 110.0, "pool_side": "BSL"}, "test", D, "computed"),
              Evidence("D-TARGET-2", "liquidity_target", "neutral", "1D", "T.", {"level": 120.0, "pool_side": "BSL"}, "test", D, "computed"),
              Evidence("D-TARGET-3", "liquidity_target", "neutral", "1D", "T.", {"level": 90.0, "pool_side": "SSL"}, "test", D, "computed")]
    return Snapshot(market_data.resolve("RELIANCE"), D, D, last, D, "stale" if stale else "current", "test",
                    items, [Unavailable("news", "No news source is connected.")], [], {})


D = "2026-06-30T00:00:00+05:30"
EARLIER = "2026-06-01T00:00:00+05:30"
BULL_CASE = [("T", "trend", "bullish", "1W", {"trend": "bullish"}, D),
             ("S", "structure_break", "bullish", "1D", {}, D),
             ("W", "liquidity_sweep", "bullish", "1D", {}, D),
             ("RS", "relative_strength", "bullish", "1D", {}, D)]
BEAR_CASE = [(i, c, "bearish", tf, {**d, **({"trend": "bearish"} if d else {})}, at) for i, c, _, tf, d, at in BULL_CASE]


def zone(side, low, high, retested):
    return ("Z", "fvg", side, "1D", {"low": low, "high": high, "retested_at": D if retested else None}, EARLIER)


def debate(tmp_path, monkeypatch, snapshot, engine=None):
    monkeypatch.setattr("nifty_swing_bot.debate.orchestrator.build_snapshot", lambda *a: snapshot)
    return asyncio.run(orchestrator(tmp_path, engine or RulesEngine()).run("RELIANCE", as_of=AS_OF))


@pytest.mark.parametrize("evidence, last, stale, verdict, failed", [
    (BULL_CASE + [zone("bullish", 97, 99, True)], 100.0, False, "BUY", None),
    (BEAR_CASE + [zone("bearish", 101, 103, True)], 100.0, False, "NO TRADE", "This side is one the rules trade"),
    (BULL_CASE[:3] + [zone("bullish", 97, 99, True)], 100.0, False, "NO TRADE", "The stock is stronger than the NIFTY 50"),
    (BULL_CASE + [zone("bullish", 97, 99, False)], 100.0, False, "WAIT", None),
    (BULL_CASE, 100.0, False, "NO TRADE", "The entry is verified"),
    (BULL_CASE + [zone("bullish", 97, 99, True)], 100.0, True, "NO TRADE", "Prices are current"),
    (BULL_CASE + [zone("bullish", 107, 108, True)], 109.0, False, "NO TRADE", "Risk/reward is at least 1:2"),
    (BULL_CASE + [zone("bullish", 80, 82, False)], 100.0, False, "NO TRADE", "The entry is within reach"),
    (BULL_CASE + [(i + "x", *rest) for i, *rest in BEAR_CASE], 100.0, False, "NO TRADE", "One side is clearly stronger"),
    ([], 100.0, False, "NO TRADE", "One side is clearly stronger"),
])
def test_verdicts(tmp_path, monkeypatch, evidence, last, stale, verdict, failed):
    r = debate(tmp_path, monkeypatch, world(evidence, last, stale))
    d = r.decision
    assert d.verdict == verdict, d.explanation
    assert failed is None or failed in [g.name for g in d.gates if not g.passed]
    assert (d.plan is None) == (verdict == "NO TRADE") and d.confidence <= 70


def test_plan_levels():
    s = world(BULL_CASE + [zone("bullish", 97, 99, True)])
    plan = build_plan(rules(BULLISH, s), s, capital=100_000, risk_pct=1)
    # three ATR below the entry; the pool at 110 is under twice that risk away, so it is skipped
    assert (plan.entry, plan.stop_loss, plan.target_1, plan.target_2) == (100.0, 94.0, 120.0, None)
    assert plan.risk_reward == 3.33 and plan.quantity == int(1000 / 6)


@pytest.mark.parametrize("last, side", [(150.0, "bullish"), (100.0, "neutral"), (60.0, "bearish")])
def test_relative_strength_skips_the_latest_month(last, side):
    days = pd.bdate_range("2025-01-01", periods=300, tz=TZ)
    nifty = pd.DataFrame({"close": 100.0}, index=days)
    stock = nifty.copy()
    stock.iloc[-100:-21, 0] = last  # 50% ahead, level, or 40% behind
    stock.iloc[-21:, 0] = 1.0  # a crash in the latest month must not count
    b = _Builder("test")
    _relative_strength(b, stock, nifty)
    assert [e.side for e in b.items] == [side]
    b = _Builder("test")
    _relative_strength(b, stock, nifty.iloc[:-1])  # dates that do not match give nothing
    _relative_strength(b, stock.iloc[-200:], nifty)
    assert b.items == []


def test_overtaken_claim_is_conceded(tmp_path, monkeypatch):
    old_break = ("OLD", "structure_break", "bullish", "1D", {}, EARLIER)
    new_break = ("NEW", "structure_break", "bearish", "1D", {}, D)
    r = debate(tmp_path, monkeypatch, world([BULL_CASE[0], old_break, new_break]))
    x = next(x for x in r.exchanges if x.challenger == "bearish")
    assert x.challenge_evidence[0].id == "NEW" and x.outcome == "conceded"
    assert any(text.startswith(x.claim_id) for text in r.decision.successfully_challenged)


class RoundsEngine(RulesEngine):
    """Rules for round 1, scripted replies afterwards."""

    def __init__(self, challenge=None, answer=None, judge=None):
        self.overrides = {k: v for k, v in dict(challenge=challenge, answer=answer, judge=judge).items() if v is not None}

    async def _call(self, name, *args):
        if name not in self.overrides:
            return await getattr(RulesEngine, name)(self, *args)
        out = self.overrides[name]
        if isinstance(out, Exception):
            raise out
        return out(*args) if callable(out) else out

    async def challenge(self, *a):
        return await self._call("challenge", *a)

    async def answer(self, *a):
        return await self._call("answer", *a)

    async def judge(self, *a):
        return await self._call("judge", *a)


BUY_WORLD = BULL_CASE + [zone("bullish", 97, 99, True), ("X", "macd", "bearish", "1D", {}, D)]


def test_invalid_challenges_are_dropped(tmp_path, monkeypatch):
    def challenge(role, snapshot, opponent):
        return [DraftChallenge("BULL-99", "No such claim.", ["X"]),
                DraftChallenge("BULL-1", "It will fall to 55.", ["X"]),
                DraftChallenge("BULL-1", "FIIs are selling.", ["X"]),
                DraftChallenge("BULL-1", "Wrong side.", ["S"])] if role is BEARISH else []

    o = orchestrator(tmp_path, RoundsEngine(challenge=challenge))
    monkeypatch.setattr("nifty_swing_bot.debate.orchestrator.build_snapshot", lambda *a: world(BUY_WORLD))
    r = asyncio.run(o.run("RELIANCE", as_of=AS_OF))
    saved = next(x for x in o.store.load(r.run_id)["reports"] if x["round"] == 2 and x["agent"] == "Bearish Analyst")
    assert "BULL-99" in saved["rejected"][0]["reasons"][0] and "55" in saved["rejected"][1]["reasons"][0]
    assert "no bearish evidence" in saved["rejected"][-1]["reasons"][0]


@pytest.mark.parametrize("answer", [
    [], [DraftAnswer("BEAR-C1", "defended", "Target is 777.", ["S"])],
    [DraftAnswer("BEAR-C1", "defended", "Trust me.", [])]])
def test_missing_or_invalid_answers_concede(tmp_path, monkeypatch, answer):
    r = debate(tmp_path, monkeypatch, world(BUY_WORLD), RoundsEngine(answer=answer))
    assert next(x for x in r.exchanges if x.id == "BEAR-C1").outcome == "conceded"


@pytest.mark.parametrize("name", ["challenge", "answer", "judge"])
def test_a_failed_round_means_no_trade(tmp_path, monkeypatch, name):
    r = debate(tmp_path, monkeypatch, world(BUY_WORLD), RoundsEngine(**{name: AgentError("down")}))
    assert r.status == "partial" and r.decision.verdict == "NO TRADE" and r.decision.plan is None


@pytest.mark.parametrize("evidence, says, expected", [
    (BUY_WORLD, "BUY", "BUY"), (BUY_WORLD, "WAIT", "WAIT"), (BUY_WORLD, "NO TRADE", "NO TRADE"),
    (BUY_WORLD, "SELL", "BUY"), (BULL_CASE, "BUY", "NO TRADE"), (BUY_WORLD, "HOLD", "BUY")])
def test_the_judge_can_only_be_more_cautious(tmp_path, monkeypatch, evidence, says, expected):
    judge = DraftJudgment(says, 40, "The case is thin.")
    r = debate(tmp_path, monkeypatch, world(evidence), RoundsEngine(judge=judge))
    assert r.decision.verdict == expected
    assert (r.decision.plan is None) == (expected == "NO TRADE")
    if says == expected:
        assert r.decision.explanation == "The case is thin." and r.decision.confidence <= 40


def test_the_judge_cannot_invent_a_number(tmp_path, monkeypatch):
    judge = DraftJudgment("WAIT", 40, "It will reach 4,321.")
    r = debate(tmp_path, monkeypatch, world(BUY_WORLD), RoundsEngine(judge=judge))
    assert r.decision.verdict == "WAIT" and "4,321" not in r.decision.explanation


# ----------------------------------------------------------------- provider
class FakeSession:
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def get(self, url, headers, timeout):
        self.requests.append((url, headers))
        status, body = self.replies.pop(0)
        resp = market_data.requests.Response()
        resp.status_code, resp._content = status, json.dumps(body).encode()
        return resp


GOOD = {"status": "success", "data": {"candles": [["2026-06-30T00:00:00+05:30", 1, 3, 1, 2, 10, 0],
                                                 ["2026-06-29T00:00:00+05:30", 1, 2, 1, 1, 10, 0]]}}


def test_provider_retries_server_errors_then_sorts_candles():
    session = FakeSession((503, {}), (429, {}), (200, GOOD))
    client = market_data.UpstoxMarketData("tok", session, backoff=0)
    df = client.daily(market_data.INDICES["NIFTY"], dt.date(2026, 6, 1), dt.date(2026, 6, 30))
    assert list(df["close"]) == [1, 2] and str(df.index.tz) == TZ
    url, headers = session.requests[-1]
    assert "NSE_INDEX%7CNifty%2050" in url and headers["Authorization"] == "Bearer tok"


def test_daily_candles_get_one_row_per_day():
    rows = [["2015-12-31T09:15:00+05:30", 1, 3, 1, 2, 10, 0], ["2015-12-31T00:00:00+05:30", 1, 3, 1, 2, 10, 0],
            ["2015-12-30T09:15:00+05:30", 1, 2, 1, 1, 10, 0]]
    client = market_data.UpstoxMarketData("", FakeSession((200, {"status": "success", "data": {"candles": rows}})))
    df = client.daily(market_data.INDICES["NIFTY"], dt.date(2015, 12, 1), dt.date(2015, 12, 31))
    assert [str(t) for t in df.index] == ["2015-12-30 00:00:00+05:30", "2015-12-31 00:00:00+05:30"]


def test_provider_does_not_retry_a_refusal():
    session = FakeSession((401, {"status": "error", "errors": [{"message": "Invalid token"}]}))
    with pytest.raises(MarketDataError, match="Invalid token"):
        market_data.UpstoxMarketData("", session, backoff=0).holidays("NSE")
    assert len(session.requests) == 1


# ------------------------------------------------------------------- Claude
def sse(text, stop_reason="end_turn"):
    events = [
        {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6", "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
         "usage": {"output_tokens": 1}},
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def claude(handler):
    import anthropic

    http = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))
    return ClaudeEngine(client=anthropic.AsyncAnthropic(api_key="test", http_client=http, max_retries=0))


def report_json(**kw):
    return json.dumps({"stance": "weak", "summary": "s", "confidence": 40, "entry_evidence_id": None,
                       "entry_condition": None, "invalidation": None, "admissions": [], "claims": [
                           {"text": "Up.", "evidence_ids": ["D-EMA-1"], "confidence": "low",
                            "counterargument": "x"}], **kw})


def test_claude_engine_request_and_reply():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=sse(report_json()))

    s = snap(UP)
    d = asyncio.run(claude(handler).analyse(BULLISH, s))
    assert d.claims[0].evidence_ids == ["D-EMA-1"]
    body = sent[0]
    assert body["model"] == "claude-opus-5-6" and body["output_config"]["format"]["type"] == "json_schema"
    assert body["messages"][0]["content"][0]["text"] == snapshot_prompt(s)
    assert "Bullish Analyst" in body["system"] and "{" not in body["system"]


def test_claude_runs_all_four_rounds(tmp_path, monkeypatch):
    replies = {
        "stance": report_json(claims=[{"text": "Up.", "evidence_ids": ["S"], "confidence": "low", "counterargument": "x"}]),
        "challenges": '{"challenges": []}', "answers": '{"answers": []}',
        "explanation": '{"verdict": "NO TRADE", "confidence": 10, "explanation": "Too thin."}'}
    asked = []

    def handler(request):
        body = json.loads(request.content)
        fields = body["output_config"]["format"]["schema"]["properties"]
        key = next(k for k in replies if k in fields)
        asked.append(key)
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=sse(replies[key]))

    r = debate(tmp_path, monkeypatch, world(BUY_WORLD), claude(handler))
    assert asked == ["stance", "stance", "challenges", "challenges", "explanation"]  # nothing to answer
    assert r.status == "complete" and r.decision.explanation == "Too thin."


@pytest.mark.parametrize("status, stop, retryable", [
    (401, None, False), (529, None, True), (200, "refusal", False), (200, "max_tokens", True)])
def test_claude_failures_become_agent_errors(status, stop, retryable):
    def handler(request):
        if status != 200:
            return httpx2.Response(status, json={"type": "error", "error": {"type": "x", "message": "m"}})
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=sse("{}", stop))

    with pytest.raises(AgentError) as err:
        asyncio.run(claude(handler).analyse(BULLISH, snap(UP)))
    assert err.value.retryable is retryable


def test_malformed_model_json_is_an_agent_error():
    for text in ("not json", "{}", '{"claims": [{"text": "x"}]}'):
        with pytest.raises(AgentError):
            parse_draft(text)
