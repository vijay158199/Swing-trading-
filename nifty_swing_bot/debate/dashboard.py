"""Pages around the debate: scanner, watchlist, performance, settings and data sources."""

from __future__ import annotations

import datetime as dt
import os

import pandas as pd
import streamlit as st

from nifty_swing_bot import config
from nifty_swing_bot.debate import agents, decision, market_data, specialists
from nifty_swing_bot.debate.backtest import (
    COST_PCT, MAX_HOLDING, CachedMarketData, replay, simulate, summarise,
)
from nifty_swing_bot.debate.evidence import STRENGTH_MARGIN, UNAVAILABLE, completed_daily
from nifty_swing_bot.debate.models import DebateResult, InstrumentError, MarketDataError, Snapshot
from nifty_swing_bot.debate.orchestrator import run_debate
from nifty_swing_bot.debate.page import RULES_TRACK_RECORD, show_result
from nifty_swing_bot.debate.store import RunStore

ORDER = ["BUY", "SELL", "WAIT", "NO TRADE"]
EFFORTS = ["low", "medium", "high", "xhigh", "max"]


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=config.MARKET_TZ)


def _day(iso: str | None) -> str:
    return pd.Timestamp(iso).strftime("%d %b %Y") if iso else ""


def _table(rows: list[dict]) -> None:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ------------------------------------------------------------ scan
def _scan(pairs: list[tuple[str, str]], capital: float, risk_pct: float) -> tuple[list[DebateResult], list[str]]:
    """Debate every pair with the rules engine, sharing one download of the index candles."""
    today = _now().date()
    provider = CachedMarketData(market_data.UpstoxMarketData(), today, today)
    results, errors = [], []
    bar = st.progress(0.0)
    for n, (symbol, exchange) in enumerate(pairs):
        bar.progress(n / len(pairs), text=f"Debating {symbol}")
        try:
            results.append(run_debate(symbol, exchange, provider=provider, engine=agents.RulesEngine(),
                                      capital=capital, risk_pct=risk_pct))
        except (InstrumentError, MarketDataError) as exc:
            errors.append(f"{symbol}: {exc}")
    bar.empty()
    results.sort(key=lambda r: (ORDER.index(r.decision.verdict), -r.decision.confidence))
    return results, errors


def _verdict_rows(results: list[DebateResult]) -> list[dict]:
    rows = []
    for r in results:
        d, p = r.decision, r.decision.plan
        rows.append({
            "Symbol": r.snapshot.instrument.symbol, "Exchange": r.snapshot.instrument.exchange,
            "Verdict": d.verdict, "Side": d.side, "Confidence": d.confidence,
            "Close": r.snapshot.last_price, "Entry": p.entry if p else None,
            "Stop-loss": p.stop_loss if p else None, "Target 1": p.target_1 if p else None,
            "Risk/reward": p.risk_reward if p else None, "Price date": _day(r.snapshot.last_price_at),
            "Failed checks": "; ".join(g.name for g in d.gates if not g.passed)})
    return rows


def liquidity_row(snapshot: Snapshot, timeframe: str) -> dict:
    """Nearest unswept pools on each side of price and the latest sweep, from the debate's evidence."""
    items = [e for e in snapshot.evidence if e.timeframe == timeframe]
    atr = next((e.data["atr"] for e in snapshot.evidence if e.category == "volatility"), None)
    level = {e.data["pool_side"]: e.data["level"] for e in items if e.category == "liquidity_pool"}
    sweep = max((e for e in items if e.category == "liquidity_sweep"), key=lambda e: e.observed_at, default=None)

    def distance(side: str) -> float | None:
        return round(abs(level[side] - snapshot.last_price) / atr, 2) if side in level and atr else None

    return {"Symbol": snapshot.instrument.symbol, "Close": snapshot.last_price,
            "Buy-side above": level.get("BSL"), "Distance up (ATR)": distance("BSL"),
            "Sell-side below": level.get("SSL"), "Distance down (ATR)": distance("SSL"),
            "Latest sweep": sweep.statement if sweep else "None in the last 10 candles"}


def _show_scan(key: str) -> None:
    if key not in st.session_state:
        return
    results, errors = st.session_state[key]
    for text in errors:
        st.error(text)
    if not results:
        return
    verdicts, pools, report = st.tabs(["Verdicts", "Liquidity pools", "Full report"])
    with verdicts:
        counts = {v: sum(r.decision.verdict == v for r in results) for v in ORDER}
        for col, (name, n) in zip(st.columns(4), counts.items()):
            col.metric(name, n)
        _table(_verdict_rows(results))
        st.warning(RULES_TRACK_RECORD)
        st.caption("End-of-day candles, not live quotes. A verdict is analysis, not an order.")
    with pools:
        timeframe = {"Daily": "1D", "Weekly": "1W"}[st.radio(
            "Timeframe", ["Daily", "Weekly"], horizontal=True, key=f"{key}_tf")]
        rows = [liquidity_row(r.snapshot, timeframe) for r in results]
        rows.sort(key=lambda row: min((row[k] for k in ("Distance up (ATR)", "Distance down (ATR)")
                                       if row[k] is not None), default=float("inf")))
        _table(rows)
        st.caption("Sorted by the nearest pool. Levels come from swing, equal and previous-period highs and "
                   "lows. Trendline liquidity is not measured.")
    with report:
        by_name = {f"{r.snapshot.instrument.symbol} ({r.decision.verdict})": r for r in results}
        show_result(by_name[st.selectbox("Report", list(by_name), key=f"{key}_report")])


def scanner(capital: float, risk_pct: float) -> None:
    st.title("Debate Scanner")
    st.caption("Runs a full debate on each symbol. Scans always use the rule-based agents, so they cost nothing.")
    everything = [*market_data.INDICES, *market_data.seed_symbols()]
    with st.form("scan"):
        cols = st.columns([4, 1])
        symbols = cols[0].multiselect("Symbols (empty means all)", everything)
        exchange = cols[1].selectbox("Exchange", ["NSE", "BSE"], help="Applies to stocks only.")
        submitted = st.form_submit_button("Scan", type="primary")
    if submitted:
        st.session_state["debate_scan"] = _scan([(s, exchange) for s in symbols or everything], capital, risk_pct)
    _show_scan("debate_scan")


# ------------------------------------------------------------ watchlist
def watchlist(capital: float, risk_pct: float) -> None:
    st.title("Debate Watchlist")
    store = RunStore()
    everything = [*market_data.INDICES, *market_data.seed_symbols()]
    with st.form("watch"):
        cols = st.columns([3, 1])
        symbol = cols[0].selectbox("Stock or index", everything, index=everything.index("RELIANCE"))
        exchange = cols[1].selectbox("Exchange", ["NSE", "BSE"], help="Applies to stocks only.")
        if st.form_submit_button("Add"):
            inst = market_data.resolve(symbol, exchange)
            store.watch(inst.symbol, inst.exchange)
    pairs = store.watchlist()
    if not pairs:
        st.info("The watchlist is empty.")
        return
    latest = {}
    for v in store.verdicts(limit=2000):
        latest.setdefault((v["symbol"], v["exchange"]), v)
    rows = []
    for pair in pairs:
        v = latest.get(pair)
        rows.append({"Symbol": pair[0], "Exchange": pair[1],
                     "Latest verdict": v["decision"]["verdict"] if v else "Not debated yet",
                     "Confidence": v["decision"]["confidence"] if v else None,
                     "Debated": pd.Timestamp(v["as_of"]).strftime("%d %b %Y, %H:%M") if v else ""})
    _table(rows)
    left, right = st.columns([1, 3])
    if left.button("Debate the watchlist", type="primary"):
        st.session_state["debate_watch_scan"] = _scan(pairs, capital, risk_pct)
        st.rerun()
    with right.popover("Remove a symbol"):
        gone = st.selectbox("Symbol", pairs, format_func=lambda p: f"{p[0]} ({p[1]})")
        if st.button("Remove"):
            store.unwatch(*gone)
            st.rerun()
    _show_scan("debate_watch_scan")


def latest_verdicts() -> None:
    """For the Overview page: the newest verdict per symbol, with trades and waits first."""
    st.subheader("Latest debates")
    newest: dict[tuple[str, str], dict] = {}
    for v in RunStore().verdicts():
        newest.setdefault((v["symbol"], v["exchange"]), v)
    ranked = sorted(newest.values(), key=lambda v: ORDER.index(v["decision"]["verdict"]))
    rows = [{"Symbol": v["symbol"], "Exchange": v["exchange"], "Verdict": v["decision"]["verdict"],
             "Confidence": v["decision"]["confidence"], "Market trend": v["decision"]["market_trend"],
             "Debated": pd.Timestamp(v["as_of"]).strftime("%d %b %Y, %H:%M")}
            for v in ranked[:10]]
    if rows:
        _table(rows)
    else:
        st.info("No debates yet. Start one on the Agent Debate or Debate Scanner page.")


# ------------------------------------------------------------ performance
def verdict_line(overall: dict) -> str:
    """What the numbers support, in one sentence."""
    span = overall["average_r_95"]
    if span is None:
        return "There are too few months with trades to judge these verdicts."
    if span[0] > 0:
        return ("The average trade made money after costs, and the 95% range stays above zero. "
                "Past results do not guarantee future ones.")
    if span[1] < 0:
        return "The average trade lost money after costs, and the 95% range stays below zero."
    return "No edge is proven: the 95% range for the average trade includes zero."


def _groups(groups: dict, label: str) -> None:
    _table([{label: name, "Trades": g["trades"], "Win rate %": g["win_rate"], "Average R": g["average_r"],
             "Random entry average R": g["random_average_r"], "Total R": g["total_r"],
             "Profit factor": g["profit_factor"]} for name, g in groups.items()])


def _backtest(run: dict) -> None:
    s, overall = run["summary"], run["summary"]["overall"]
    st.write(f"{s['symbols']} symbols, {_day(run['start_date'])} to {_day(run['end_date'])}, "
             f"{sum(s['verdicts'].values()):,} debates by the rule-based agents.")
    for symbol, error in s.get("errors", {}).items():
        st.error(f"{symbol} is missing from these results. {error}")
    if overall is None:
        st.info("No BUY or SELL verdict finished as a trade in this period.")
        return
    st.info(verdict_line(overall))
    span = overall["average_r_95"]
    tiles = [("Finished trades", overall["trades"]), ("Win rate", f"{overall['win_rate']:.1f}%"),
             ("Average per trade", f"{overall['average_r']:+.2f}R"),
             ("95% range", f"{span[0]:+.2f}R to {span[1]:+.2f}R" if span else "Too few months"),
             ("Random entry average", f"{overall['random_average_r']:+.2f}R"
              if overall["random_average_r"] is not None else "Not available"),
             ("Worst losing stretch", f"{overall['max_drawdown_r']:.1f}R")]
    for row in (tiles[:3], tiles[3:]):
        for col, (name, value) in zip(st.columns(3), row):
            col.metric(name, value)
    st.caption(f"R is the amount risked per trade, after {run['cost_pct']:g}% round-trip costs. Random entry takes "
               "the same stocks, sides and distances on random dates.")

    closed = sorted((t for t in run["trades"] if t["status"] == "closed"), key=lambda t: t["exit_at"])
    curve = pd.DataFrame({"Exit date": [pd.Timestamp(t["exit_at"]).date() for t in closed],
                          "Total R": pd.Series([t["net_r"] for t in closed]).cumsum()})
    st.markdown("#### Total result over time, in R")
    st.line_chart(curve.groupby("Exit date").last(), y="Total R", y_label="Total R", x_label="Exit date")
    left, right = st.columns(2)
    with left:
        st.markdown("#### By verdict")
        _groups(s["by_side"], "Verdict")
    with right:
        st.markdown("#### By year of entry")
        _groups(s["by_year"], "Year")
    with st.expander("Verdict counts and failed checks"):
        _table([{"Verdict": v, "Debates": s["verdicts"].get(v, 0)} for v in ORDER])
        _table([{"Failed check": k, "Debates": n} for k, n in
                sorted(s["failed_gates"].items(), key=lambda kv: -kv[1])])
    with st.expander(f"Trades ({len(run['trades'])})"):
        _table([{"Symbol": t["symbol"], "Verdict": "BUY" if t["side"] == "bullish" else "SELL",
                 "Verdict date": _day(t["signal_at"]), "Entry date": _day(t["entry_at"]), "Entry": t["entry"],
                 "Stop-loss": t["stop_loss"], "Target": t["target"], "Exit date": _day(t["exit_at"]),
                 "Exit": t["exit"], "Result": t["detail"], "Net R": t["net_r"]} for t in run["trades"]])
    with st.expander("How this is measured, and its limits"):
        st.markdown(
            f"- Each debate sees only candles up to that day's close. Entry is the next open.\n"
            f"- Exit is the stop, target 1 or {MAX_HOLDING} sessions. If one candle touches both levels, the stop "
            "counts.\n"
            "- One trade per symbol at a time, and no limit across symbols, so many trades can be open together.\n"
            "- The symbols are today's list. Companies that dropped out are missing, which flatters BUY results.\n"
            "- SELL results assume a short position held overnight, which needs futures or options for a stock.\n"
            "- News, order flow and FII/DII played no part.")
    st.caption(config.DISCLAIMER_BACKTEST)


def track(verdicts: list[dict], provider) -> list[dict]:
    """What happened after each saved BUY or SELL verdict; repeats on the same day count once."""
    rows, seen = [], set()
    now = _now()
    for v in verdicts:
        d, as_of = v["decision"], pd.Timestamp(v["as_of"])
        key = (v["symbol"], v["exchange"], as_of.date())
        if d["verdict"] not in ("BUY", "SELL") or key in seen:
            continue
        seen.add(key)
        p = d["plan"]
        daily = completed_daily(provider.daily(market_data.resolve(v["symbol"], v["exchange"]),
                                               as_of.date(), now.date()), now)
        opens = daily.index + pd.Timedelta(config.MARKET_OPEN + ":00")
        o = simulate(d["side"], p["stop_loss"], p["target_1"], abs(p["entry"] - p["stop_loss"]),
                     daily[opens > as_of])
        rows.append({"Symbol": v["symbol"], "Exchange": v["exchange"], "Verdict": d["verdict"],
                     "Debated": as_of.strftime("%d %b %Y, %H:%M"), "Agents": v["engine"],
                     "Entry": o.entry, "Status": o.status.capitalize(), "Detail": o.detail, "Net R": o.net_r})
    return rows


def performance() -> None:
    st.title("Debate Performance")
    store = RunStore()
    results, saved, new = st.tabs(["Backtest", "My saved verdicts", "Run a backtest"])
    with results:
        runs = store.backtests()
        if runs:
            _backtest(runs[st.selectbox(
                "Backtest", range(len(runs)),
                format_func=lambda i: f"{_day(runs[i]['start_date'])} to {_day(runs[i]['end_date'])}, "
                                      f"{len(runs[i]['symbols'])} symbols")])
        else:
            st.info("No backtest yet. Run one in the last tab.")
    with saved:
        st.write("Follows each BUY and SELL verdict saved by this dashboard from the next open onwards.")
        if st.button("Check outcomes"):
            try:
                rows = track(store.verdicts(limit=5000), market_data.UpstoxMarketData())
                _table(rows) if rows else st.info("No BUY or SELL verdict has been saved yet.")
            except MarketDataError as exc:
                st.error(f"Outcomes could not be checked. {exc}")
    with new:
        with st.form("debate_backtest"):
            symbols = st.multiselect("Symbols", [*market_data.INDICES, *market_data.seed_symbols()],
                                     default=["RELIANCE", "HDFCBANK"])
            years = st.slider("Years", 0.5, 5.0, 1.0, 0.5)
            submitted = st.form_submit_button("Run", type="primary")
        st.caption("Expect about one minute per symbol and year. For every symbol, run "
                   "`python -m nifty_swing_bot.debate.backtest --years 3` in a terminal.")
        if submitted and symbols:
            end = _now().date()
            start = end - dt.timedelta(days=round(365.25 * years))
            done, errors = [], {}
            bar = st.progress(0.0)
            for n, symbol in enumerate(symbols):
                try:
                    done.append(replay(symbol, "NSE", start, end, on_day=lambda share: bar.progress(
                        (n + share) / len(symbols), text=f"Replaying {symbol}")))
                except (InstrumentError, MarketDataError) as exc:
                    errors[symbol] = str(exc)
            store.save_backtest(start, end, symbols, COST_PCT, {**summarise(done), "errors": errors},
                                [t for r in done for t in r["trades"]])
            st.rerun()


# ------------------------------------------------------------ settings and sources
def agent_settings() -> None:
    st.title("Agent Settings")
    store = RunStore()
    chosen = store.settings()
    engine = chosen["engine"] or os.environ.get("DEBATE_ENGINE", "rules")
    model = chosen["model"] or os.environ.get("DEBATE_MODEL", "claude-opus-5-6")
    effort = chosen["effort"] or os.environ.get("DEBATE_EFFORT", "medium")
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    with st.form("agents"):
        names = {"rules": "Fixed rules (free)", "claude": "Claude (billed per debate)"}
        new_engine = st.radio("Analysts and Decision Maker", list(names), format_func=names.get,
                              index=list(names).index(engine) if engine in names else 0)
        new_model = st.text_input("Claude model", model)
        new_effort = st.select_slider("Claude effort", EFFORTS, value=effort if effort in EFFORTS else "medium")
        saved = st.form_submit_button("Save", type="primary")
    if saved:
        store.save_settings(new_engine, new_model.strip(), new_effort)
        engine = new_engine
        st.success("Saved. The next debate on the Agent Debate page uses this.")
    if engine == "claude" and not has_key:
        st.error("ANTHROPIC_API_KEY is not set, so Claude debates will fail. Put it in the .env file, not here.")
    st.subheader("Agents")
    _table([
        {"Agent": "Bullish Analyst", "Runs on": engine, "Rounds": "1, 2, 3"},
        {"Agent": "Bearish Analyst", "Runs on": engine, "Rounds": "1, 2, 3"},
        *({"Agent": name, "Runs on": how, "Rounds": "1"} for name, how in (
            ("Technical Analyst", "rules"), ("Liquidity Analyst", "rules"), ("Risk Management Analyst", "rules"),
            ("Order Flow Analyst", "rules; only traded volume is available"),
            ("News and Fundamental Analyst", "no source connected"))),
        {"Agent": "Final Decision Maker", "Runs on": "coded checks" + (", then Claude" if engine == "claude" else ""),
         "Rounds": "4"}])
    for role in (agents.BULLISH, agents.BEARISH):
        with st.expander(f"{role.name}: prompt for Claude"):
            st.text(agents.ClaudeEngine.system_prompt(role))
    with st.expander("Final Decision Maker: prompt for Claude"):
        st.text(agents.JUDGE_SYSTEM)
    st.subheader("Fixed checks")
    st.write("These protect against forced trades and are set in code.")
    _table([
        {"Check": "Share of evidence the stronger side needs", "Value": f"{agents.SUPPORTED_SHARE:.0%}"},
        {"Check": "Minimum risk/reward to target 1", "Value": f"1:{config.MIN_RISK_REWARD:g}"},
        {"Check": "Furthest entry from the last close", "Value": f"{decision.MAX_ENTRY_DISTANCE_ATR:g} ATR"},
        {"Check": "Tightest stop-loss", "Value": f"{specialists.MIN_STOP_ATR:g} ATR"},
        {"Check": "Sides that can be traded", "Value": "BUY only; a bearish case becomes NO TRADE"},
        {"Check": "12-month lead over the NIFTY 50 a stock needs", "Value": f"{STRENGTH_MARGIN:.0%}"},
        {"Check": "Highest confidence on price data alone", "Value": str(decision.MAX_CONFIDENCE_PRICE_ONLY)}])


def data_sources() -> None:
    st.title("Data Sources")
    st.write("Tokens and keys belong in the `.env` file. This page only shows whether they are set.")
    _table([{"Setting": name, "Status": "Set" if os.environ.get(name) else "Not set", "Needed for": use}
            for name, use in (
                ("UPSTOX_ACCESS_TOKEN", "News, FII/DII, quotes and depth. Candles work without it."),
                ("ANTHROPIC_API_KEY", "Debates by Claude"))])
    if st.button("Test the price source", type="primary"):
        provider = market_data.UpstoxMarketData()
        today = _now().date()
        rows = []
        for name, inst in (("NSE stock", market_data.resolve("RELIANCE", "NSE")),
                           ("BSE stock", market_data.resolve("RELIANCE", "BSE")),
                           *((i.name, i) for i in market_data.INDICES.values()),
                           ("India VIX", market_data.INDIA_VIX)):
            try:
                df = provider.daily(inst, today - dt.timedelta(days=15), today)
                rows.append({"Input": f"{name}, daily candles", "Status": "Working" if len(df) else "Empty reply",
                             "Latest candle": df.index[-1].strftime("%d %b %Y") if len(df) else ""})
            except MarketDataError as exc:
                rows.append({"Input": f"{name}, daily candles", "Status": f"Failed: {exc}", "Latest candle": ""})
        try:
            n = len(provider.holidays("NSE"))
            rows.append({"Input": "Exchange holidays", "Status": "Working" if n else "Empty reply", "Latest candle": ""})
        except MarketDataError as exc:
            rows.append({"Input": "Exchange holidays", "Status": f"Failed: {exc}", "Latest candle": ""})
        _table(rows)
    st.subheader("Not connected")
    _table([{"Input": u.category.replace("_", " "), "Reason": u.reason} for u in UNAVAILABLE]
           + [{"Input": "MCX crude", "Reason": "No reliable source is confirmed."}])
    st.caption("Upstox allows its data for your own private use only. Showing it to other people needs a licensed vendor.")
