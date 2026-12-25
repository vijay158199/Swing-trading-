"""Streamlit page for the agent debate and its final report."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nifty_swing_bot.debate import market_data
from nifty_swing_bot.debate.models import (
    AgentReport, DebateResult, Decision, Evidence, Exchange, InstrumentError, MarketDataError, Snapshot,
    SpecialistReport,
)
from nifty_swing_bot.debate.orchestrator import run_debate

# Backtest of all 55 symbols, 25 Dec 2023 to 24 Dec 2026. Update it whenever the rules change.
RULES_TRACK_RECORD = ("Rule-based BUY verdicts have no proven edge. In a three-year backtest, 32 trades had 31% winners "
                      "and lost 0.13 of the amount risked on average, after costs. Do not trade on them alone.")
VERDICT_BOX = {"BUY": st.success, "SELL": st.error, "WAIT": st.warning, "NO TRADE": st.info}


def _when(iso: str) -> str:
    ts = pd.Timestamp(iso)
    return ts.strftime("%d %b %Y" if (ts.hour, ts.minute) == (0, 0) else "%d %b %Y, %H:%M")


def _header(snapshot: Snapshot) -> None:
    inst = snapshot.instrument
    st.subheader(f"{inst.name} ({inst.symbol}, {inst.exchange})")
    cols = st.columns(3)
    cols[0].metric("Last completed close", f"Rs. {snapshot.last_price:,.2f}")
    cols[1].metric("Price date", _when(snapshot.last_price_at))
    cols[2].metric("Analysis time (IST)", _when(snapshot.as_of))
    st.caption(f"{snapshot.delay_label}. Source: {market_data.SOURCE}.")
    if snapshot.data_status == "stale":
        st.error("Stale data: the latest candle is older than the last trading session.")
    for note in snapshot.notes:
        st.warning(note)


def _evidence(items: list[Evidence]) -> None:
    for e in items:
        st.markdown(f"**{e.id}**, {e.timeframe}, {_when(e.observed_at)}  \n{e.statement}  \n"
                    f"{'Provider value' if e.kind == 'market_data' else 'Computed by rule'} from {e.source}")
        st.json(e.data, expanded=False)


def _decision(d: Decision) -> None:
    st.markdown("### Final decision")
    VERDICT_BOX[d.verdict](f"**{d.verdict}**. Confidence {d.confidence}/100")
    if d.engine == "rules" and d.verdict != "NO TRADE":
        st.warning(RULES_TRACK_RECORD)
    st.write(d.explanation)
    st.write(f"**Market trend:** {d.market_trend}")
    if d.plan is None:
        st.write("**NO ENTRY**")
    else:
        p = d.plan
        if d.verdict == "WAIT":
            st.caption("Levels to watch. The entry condition has not been met.")
        quantity = ("Not sized for an index" if p.quantity is None else
                    f"{p.quantity:,}" if p.quantity else "0. One share would exceed your risk limit")
        cells = [("Direction", "Buy" if p.side == "bullish" else "Sell"),
                 ("Entry zone", f"{p.zone.low:,.2f} to {p.zone.high:,.2f}"), ("Entry price", f"{p.entry:,.2f}"),
                 ("Stop-loss", f"{p.stop_loss:,.2f}"),
                 ("Target 1", f"{p.target_1:,.2f}" if p.target_1 else "None verified"),
                 ("Target 2", f"{p.target_2:,.2f}" if p.target_2 else "None verified"),
                 ("Risk/reward", f"1:{p.risk_reward:.2f}" if p.risk_reward else "Not available"),
                 ("Quantity", quantity)]
        st.dataframe(pd.DataFrame(cells, columns=["Level", "Value"]), hide_index=True, width="stretch")
        st.write(f"**Invalidation:** {p.invalidation}")
    with st.expander("Checks behind the verdict", expanded=d.verdict == "NO TRADE"):
        for g in d.gates:
            st.write(f"{'Passed' if g.passed else '**Failed**'}: {g.name}. {g.detail}")
    left, right = st.columns(2)
    left.write(f"**Strongest bullish argument:** {d.strongest_bullish or 'None'}")
    right.write(f"**Strongest bearish argument:** {d.strongest_bearish or 'None'}")
    for title, items in (("Arguments successfully challenged", d.successfully_challenged),
                         ("Unresolved risks", d.unresolved_risks)):
        with st.expander(f"{title} ({len(items)})"):
            for text in items:
                st.write(f"- {text}")


def _message(side: str, title: str, text: str, items: list[Evidence]) -> None:
    left, right = st.columns([3, 1]) if side == "bullish" else reversed(st.columns([1, 3]))
    with left, st.container(border=True):
        st.markdown(f"**{'Bullish' if side == 'bullish' else 'Bearish'} Analyst**, {title}")
        st.write(text)
        if items:
            with st.expander("Evidence: " + ", ".join(e.id for e in items)):
                _evidence(items)


def _debate(result: DebateResult) -> None:
    st.markdown("#### Round 1: independent analysis")
    for r in (result.bullish, result.bearish):
        claims = "".join(f"\n- **{c.id}** {c.text}" for c in r.claims)
        _message(r.side, f"confidence {r.confidence}/100", r.summary + "\n" + claims, [])
    exchanges: list[Exchange] = result.exchanges
    if not exchanges:
        st.info("No challenge was made.")
        return
    st.markdown("#### Round 2: cross-examination")
    for x in exchanges:
        _message(x.challenger, f"challenges {x.claim_id}", x.challenge, x.challenge_evidence)
    st.markdown("#### Round 3: rebuttal")
    for x in exchanges:
        verb = "defends" if x.outcome == "defended" else "concedes"
        _message(x.defender, f"{verb} {x.claim_id}", x.answer, x.answer_evidence)
    st.markdown("#### Round 4: final judgment")
    _, centre, _ = st.columns([1, 4, 1])
    with centre, st.container(border=True):
        st.markdown(f"**Decision Maker**: {result.decision.verdict}")
        st.write(result.decision.explanation)


def _specialist(r: SpecialistReport) -> None:
    with st.expander(f"{r.agent}: {r.summary}"):
        st.write(f"Status: {r.status}. Lean: {r.lean}.")
        for text in r.missing:
            st.write(f"Not checked: {text}")
        if r.findings:
            st.dataframe(pd.DataFrame([{"ID": e.id, "Finding": e.statement} for e in r.findings]),
                         hide_index=True)


def _report(report: AgentReport) -> None:
    st.markdown(f"### {report.agent}")
    if report.status == "failed":
        st.error(f"{report.summary} {report.error}")
        return
    st.progress(report.confidence / 100, text=f"Confidence {report.confidence}/100")
    st.write(report.summary)

    if report.entry:
        st.success(f"Entry zone: {report.entry.low:,.2f} to {report.entry.high:,.2f} "
                   f"({report.entry.evidence_id})")
        for label, text in (("Entry condition", report.entry_condition),
                            ("Invalidation", report.invalidation)):
            if text:
                st.write(f"**{label}:** {text}")
    else:
        st.info("NO ENTRY")

    for claim in report.claims:
        with st.expander(f"{claim.id}: {claim.text} ({claim.confidence} confidence)"):
            st.write(f"**Counterargument:** {claim.counterargument}")
            _evidence(claim.evidence)
    for text in report.admissions:
        st.write(f"Admitted: {text}")
    if report.rejected:
        with st.expander(f"Rejected by the evidence check ({len(report.rejected)})"):
            for r in report.rejected:
                st.write(f"{r.text}  \nReason: {'; '.join(r.reasons)}")


def render(capital: float, risk_pct: float) -> None:
    st.title("Agent Debate")
    st.caption("Two analysts argue from the same evidence, and a Decision Maker judges the debate. "
               "Analysis only; no orders are placed.")
    with st.form("debate"):
        cols = st.columns([2, 1, 1])
        symbols = [*market_data.INDICES, *market_data.seed_symbols()]
        symbol = cols[0].selectbox("Stock or index", symbols, index=symbols.index("RELIANCE"))
        exchange = cols[1].selectbox("Exchange", ["NSE", "BSE"], help="Applies to stocks only.")
        intraday = cols[2].checkbox("Include 15-minute")
        submitted = st.form_submit_button("Analyse", type="primary")
    if submitted:
        st.session_state.pop("debate_result", None)
        try:
            with st.status("Starting the debate") as status:
                def step(text: str) -> None:
                    status.update(label=text)
                    st.write(text)

                result = run_debate(symbol, exchange, intraday=intraday, capital=capital,
                                    risk_pct=risk_pct, on_step=step)
                status.update(label=f"Debate {result.status}", state="complete")
            st.session_state["debate_result"] = result
        except (InstrumentError, MarketDataError) as exc:
            st.error(f"No analysis was made. {exc}")

    result = st.session_state.get("debate_result")
    if result is not None:
        show_result(result)


def show_result(result: DebateResult) -> None:
    _header(result.snapshot)
    if result.status != "complete":
        st.error(f"The debate is {result.status}: an agent failed, so no trade is allowed.")
    decision, debate, analysts, evidence = st.tabs(["Final report", "Debate", "Analyst reports", "Evidence"])
    with decision:
        _decision(result.decision)
        st.markdown("### Specialists")
        for r in result.specialists:
            _specialist(r)
    with debate:
        _debate(result)
    with analysts:
        left, right = st.columns(2)
        with left:
            _report(result.bullish)
        with right:
            _report(result.bearish)
    with evidence:
        for u in result.snapshot.unavailable:
            st.write(f"**Unavailable, {u.category.replace('_', ' ')}:** {u.reason}")
        st.dataframe(pd.DataFrame([{
            "ID": e.id, "Side": e.side, "Timeframe": e.timeframe, "Candle": _when(e.observed_at),
            "Evidence": e.statement} for e in result.snapshot.evidence]), hide_index=True)
    st.caption(f"Engine: {result.bullish.engine}. Specialists: rules. Run {result.run_id}, snapshot "
               f"SHA-256 {result.snapshot_sha256[:16]}.")
