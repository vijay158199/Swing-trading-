"""Streamlit page for round 1 of the agent debate."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nifty_swing_bot.debate import market_data
from nifty_swing_bot.debate.models import AgentReport, InstrumentError, MarketDataError, Snapshot
from nifty_swing_bot.debate.orchestrator import run_round_one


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
        with st.expander(f"{claim.text} ({claim.confidence} confidence)"):
            st.write(f"**Counterargument:** {claim.counterargument}")
            for e in claim.evidence:
                st.markdown(f"**{e.id}**, {e.timeframe}, {_when(e.observed_at)}  \n"
                            f"{e.statement}  \n"
                            f"{'Provider value' if e.kind == 'market_data' else 'Computed by rule'} "
                            f"from {e.source}")
                st.json(e.data, expanded=False)
    for text in report.admissions:
        st.write(f"Admitted: {text}")
    if report.rejected:
        with st.expander(f"Rejected by the evidence check ({len(report.rejected)})"):
            for r in report.rejected:
                st.write(f"{r.text}  \nReason: {'; '.join(r.reasons)}")


def render() -> None:
    st.title("Agent Debate")
    st.caption("Round 1: independent analysis. The cross-examination, rebuttal and final decision "
               "rounds are not built yet, so this page gives no verdict.")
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
            with st.spinner("Fetching candles and running both agents..."):
                st.session_state["debate_result"] = run_round_one(symbol, exchange, intraday=intraday)
        except (InstrumentError, MarketDataError) as exc:
            st.error(f"No analysis was made. {exc}")

    result = st.session_state.get("debate_result")
    if result is None:
        return
    _header(result.snapshot)
    left, right = st.columns(2)
    with left:
        _report(result.bullish)
    with right:
        _report(result.bearish)
    with st.expander("Data that was not available"):
        for u in result.snapshot.unavailable:
            st.write(f"**{u.category.replace('_', ' ')}:** {u.reason}")
    with st.expander(f"All evidence ({len(result.snapshot.evidence)})"):
        st.dataframe(pd.DataFrame([{
            "ID": e.id, "Side": e.side, "Timeframe": e.timeframe, "Candle": _when(e.observed_at),
            "Evidence": e.statement} for e in result.snapshot.evidence]), hide_index=True)
    st.caption(f"Engine: {result.bullish.engine}. Run {result.run_id}, snapshot SHA-256 "
               f"{result.snapshot_sha256[:16]}. Analysis only; no orders are placed.")
