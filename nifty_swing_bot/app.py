"""
Section 35: Streamlit dashboard.

Run with:  streamlit run nifty_swing_bot/app.py

Every page is defensive about missing data -- EOD fetches need outbound
network access to NSE (via jugaad-data) and intraday needs OpenChart or a
broker API (Section 2A). When those aren't reachable the dashboard says so
explicitly instead of crashing or fabricating numbers.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

# `streamlit run` puts this folder on the path, but the imports below need its parent.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from nifty_swing_bot import config
from nifty_swing_bot.backtest.engine import run_backtest
from nifty_swing_bot.backtest.metrics import compute_equity_curve
from nifty_swing_bot.backtest.report import export_backtest_report
from nifty_swing_bot.charts.screenshots import generate_backtest_screenshots
from nifty_swing_bot.charts.setup_chart import generate_setup_chart
from nifty_swing_bot.data.cleaner import clean_ohlcv
from nifty_swing_bot.data.downloader import DataUnavailableError, get_multi_timeframe_eod
from nifty_swing_bot.data.intraday_downloader import IntradayUnavailableError, get_multi_timeframe_intraday
from nifty_swing_bot.data.nifty50 import get_nifty50_symbols
from nifty_swing_bot.debate import dashboard as debate_dashboard
from nifty_swing_bot.debate import page as debate_page
from nifty_swing_bot.live.monitor import LiveMonitor, gap_status_display
from nifty_swing_bot.strategy.signal_engine import evaluate_symbol, format_signal_text

st.set_page_config(page_title="NIFTY 50 ICT/SMC Swing Bot", layout="wide")

PAGES = [
    "Overview", "NIFTY 50 Scanner", "Liquidity Scanner", "Top A+ Setups",
    "Selected Stock", "Backtesting", "Gap Analysis", "Live Monitor",
    "Trade History", "Charts/Screenshots", "Risk Management", "Settings",
    "Agent Debate", "Debate Scanner", "Debate Watchlist", "Debate Performance",
    "Agent Settings", "Data Sources",
]


# ------------------------------------------------------------------
# Data loading (cached)
# ------------------------------------------------------------------
@st.cache_data(show_spinner=True, ttl=3600)
def load_symbol_data(symbol: str, start: dt.date, end: dt.date) -> dict:
    result, errors = {}, []
    try:
        eod = get_multi_timeframe_eod(symbol, start=start, end=end)
        for tf, df in eod.items():
            cleaned, report = clean_ohlcv(df, symbol, tf)
            result[tf] = cleaned
            if not report.is_clean:
                errors.append(report.summary())
    except DataUnavailableError as exc:
        errors.append(f"EOD data unavailable for {symbol}: {exc}")
        result["1D"], result["1W"], result["1M"] = (pd.DataFrame(),) * 3

    try:
        intraday = get_multi_timeframe_intraday(symbol, start=start, end=end)
        result["4H"], result["1H"] = intraday["4H"], intraday["1H"]
        result["_intraday_source"] = intraday["source"]
        result["_intraday_available_from"] = intraday["available_from"]
    except IntradayUnavailableError as exc:
        errors.append(str(exc))
        result["4H"], result["1H"] = pd.DataFrame(), pd.DataFrame()
        result["_intraday_source"] = config.INTRADAY_DATA_SOURCE
        result["_intraday_available_from"] = None

    result["_errors"] = errors
    return result


def load_universe(symbols: list, start: dt.date, end: dt.date) -> dict:
    data = {}
    progress = st.progress(0.0, text="Loading data...")
    for i, sym in enumerate(symbols):
        data[sym] = load_symbol_data(sym, start, end)
        progress.progress((i + 1) / len(symbols), text=f"Loaded {sym}")
    progress.empty()
    return data


def show_data_errors(data: dict) -> None:
    all_errors = []
    for sym, d in data.items():
        for err in d.get("_errors", []):
            all_errors.append(f"**{sym}**: {err}")
    if all_errors:
        with st.expander(f"Data warnings ({len(all_errors)})", expanded=False):
            for e in all_errors:
                st.write(e)


def sidebar_controls() -> dict:
    st.sidebar.title("NIFTY 50 Swing Bot")
    page = st.sidebar.radio("Navigate", PAGES)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Risk settings")
    capital = st.sidebar.number_input("Account Capital (Rs.)", value=float(config.ACCOUNT_CAPITAL), step=1000.0)
    risk_pct = st.sidebar.number_input("Risk per trade (%)", value=float(config.RISK_PER_TRADE_PERCENT), step=0.25)
    st.sidebar.markdown("---")
    st.sidebar.caption(config.DISCLAIMER_RESEARCH)
    return {"page": page, "capital": capital, "risk_pct": risk_pct}


# ------------------------------------------------------------------
# Pages
# ------------------------------------------------------------------
def page_overview():
    st.title("Overview")
    st.write(
        "NIFTY 50 bullish-only ICT/SMC swing trading research tool. "
        "Target: ~4-5 highest-quality setups per month -- never forced."
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Direction", "LONG ONLY")
    col2.metric("Target trades/month", f"{config.TARGET_TRADES_PER_MONTH_MIN}-{config.TARGET_TRADES_PER_MONTH_MAX}")
    col3.metric("Min RR", f"1:{config.MIN_RISK_REWARD}")
    st.info(config.DISCLAIMER_RESEARCH)
    st.markdown(
        "**Intraday data source:** `%s` -- required for 4H/1H entry confirmation "
        "(Section 2A). Monthly/Weekly/Daily always run on EOD data regardless."
        % config.INTRADAY_DATA_SOURCE
    )
    debate_dashboard.latest_verdicts()


def page_scanner(capital, risk_pct):
    st.title("NIFTY 50 Scanner")
    all_symbols = get_nifty50_symbols()
    symbols = st.multiselect("Symbols to scan", all_symbols, default=all_symbols[:10])
    years = st.slider("Lookback (years)", 1, config.BACKTEST_YEARS_MAX, 3)
    if st.button("Run scan", type="primary") and symbols:
        end = dt.date.today()
        start = end - dt.timedelta(days=365 * years)
        data = load_universe(symbols, start, end)
        show_data_errors(data)

        rows = []
        for sym in symbols:
            d = data[sym]
            if d.get("1D", pd.DataFrame()).empty:
                continue
            result = evaluate_symbol(sym, d, d["1D"].index[-1], capital=capital, risk_pct=risk_pct)
            rows.append({
                "Symbol": sym, "State": result.state, "Decision": result.decision,
                "Grade": result.score.grade if result.score else "-",
                "Score": round(result.score.total, 1) if result.score else None,
                "Entry": round(result.setup.entry, 2) if result.setup else None,
                "SL": round(result.setup.stop_loss, 2) if result.setup else None,
                "Target": round(result.setup.target, 2) if result.setup else None,
                "RR": round(result.setup.risk_reward, 2) if result.setup else None,
                "Reason": "; ".join(result.reasons),
            })
        st.session_state["scan_results"] = rows
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.warning("NO A+ SETUP - NO TRADE (no symbols produced usable data).")


def page_liquidity_scanner(capital, risk_pct):
    st.title("Liquidity Scanner")
    all_symbols = get_nifty50_symbols()
    symbol = st.selectbox("Symbol", all_symbols)
    years = st.slider("Lookback (years)", 1, config.BACKTEST_YEARS_MAX, 2, key="liq_years")
    if st.button("Scan liquidity"):
        end = dt.date.today()
        start = end - dt.timedelta(days=365 * years)
        d = load_symbol_data(symbol, start, end)
        show_data_errors({symbol: d})
        from nifty_swing_bot.strategy.liquidity import build_liquidity_pool

        for tf in ("1D", "1W", "1M"):
            df = d.get(tf, pd.DataFrame())
            if df.empty:
                continue
            pool = build_liquidity_pool(df, tf)
            st.subheader(f"{tf} liquidity levels ({len(pool)})")
            rows = [{
                "Type": lvl.level_type, "Side": lvl.side, "Price": round(lvl.price, 2),
                "Star": lvl.star_rank, "Confirmed": str(lvl.confirmed_at), "Swept": lvl.swept,
            } for lvl in sorted(pool, key=lambda l: l.confirmed_at, reverse=True)[:25]]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)


def page_top_setups():
    st.title("Top A+ Setups")
    rows = st.session_state.get("scan_results")
    if not rows:
        st.info("Run the NIFTY 50 Scanner page first.")
        return
    df = pd.DataFrame(rows)
    top = df[df["Decision"] == "TRADE"].sort_values("Score", ascending=False)
    if top.empty:
        st.warning("NO A+ SETUP - NO TRADE")
    else:
        st.dataframe(top, use_container_width=True)


def page_selected_stock(capital, risk_pct):
    st.title("Selected Stock Analysis")
    all_symbols = get_nifty50_symbols()
    symbol = st.selectbox("Stock", all_symbols, key="selected_stock")
    years = st.slider("Lookback (years)", 1, config.BACKTEST_YEARS_MAX, 3, key="sel_years")
    if st.button("Analyze", type="primary"):
        end = dt.date.today()
        start = end - dt.timedelta(days=365 * years)
        d = load_symbol_data(symbol, start, end)
        show_data_errors({symbol: d})
        if d.get("1D", pd.DataFrame()).empty:
            st.error("No daily data available for this symbol.")
            return

        result = evaluate_symbol(symbol, d, d["1D"].index[-1], capital=capital, risk_pct=risk_pct)
        st.code(format_signal_text(result), language=None)

        st.subheader("Historical backtest")
        bt = run_backtest([symbol], {symbol: d}, capital=capital, risk_pct=risk_pct)
        m = bt.metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Win Rate", f"{m.win_rate:.1f}%")
        c2.metric("Profit Factor", f"{m.profit_factor:.2f}" if m.profit_factor != float("inf") else "inf")
        c3.metric("Expectancy", f"{m.expectancy_r:.2f}R")
        c4.metric("Max Drawdown", f"{m.max_drawdown_pct:.1f}%")
        st.caption(config.DISCLAIMER_BACKTEST)

        st.subheader("Setup screenshot")
        try:
            img_path = generate_setup_chart(symbol, d["1D"], result)
            st.image(str(img_path))
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Could not render chart: {exc}")


def page_backtesting(capital, risk_pct):
    st.title("Backtesting")
    all_symbols = get_nifty50_symbols()
    symbols = st.multiselect("Symbols", all_symbols, default=all_symbols[:5], key="bt_symbols")
    years = st.slider("Backtest window (years)", config.BACKTEST_YEARS_MIN, config.BACKTEST_YEARS_MAX, 3, key="bt_years")
    if st.button("Run backtest", type="primary") and symbols:
        end = dt.date.today()
        start = end - dt.timedelta(days=365 * years)
        data = load_universe(symbols, start, end)
        show_data_errors(data)

        result = run_backtest(symbols, data, start=start, end=end, capital=capital, risk_pct=risk_pct)
        st.session_state["backtest_result"] = result
        m = result.metrics

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Trades", m.total_trades)
        c2.metric("Win Rate", f"{m.win_rate:.1f}%")
        c3.metric("Profit Factor", f"{m.profit_factor:.2f}" if m.profit_factor != float("inf") else "inf")
        c4, c5, c6 = st.columns(3)
        c4.metric("Expectancy", f"{m.expectancy_r:.2f}R")
        c5.metric("Max Drawdown", f"{m.max_drawdown_pct:.1f}%")
        c6.metric("Trades/Month", f"{m.trades_per_month:.2f}")

        st.caption(config.DISCLAIMER_BACKTEST)

        if m.gap_win_rates:
            st.subheader("Gap statistics")
            st.dataframe(pd.DataFrame([m.gap_win_rates]).T.rename(columns={0: "Win Rate %"}))

        st.subheader("Data source / date-range used (Section 2A)")
        st.json(result.data_source_report)

        if st.button("Export Excel/CSV report"):
            paths = export_backtest_report(result, "_".join(symbols)[:40])
            st.success(f"Exported: {paths['csv'].name}, {paths['xlsx'].name}")


def page_gap_analysis(capital, risk_pct):
    st.title("Gap Analysis")
    result = st.session_state.get("backtest_result")
    if result is None:
        st.info("Run a backtest first (Backtesting page).")
        return
    m = result.metrics
    st.write(f"Overall Win Rate: **{m.win_rate:.1f}%**")
    for bucket, wr in m.gap_win_rates.items():
        st.write(f"{bucket} Win Rate: **{wr:.1f}%**")
    gap_trades = pd.DataFrame([{
        "symbol": t.symbol, "entry_time": t.entry_time, "gap_bucket": t.gap_bucket,
        "gap_pct": round(t.gap_pct, 2), "pnl": round(t.pnl, 2), "exit_reason": t.exit_reason,
    } for t in result.trades])
    if not gap_trades.empty:
        st.dataframe(gap_trades, use_container_width=True)


def page_live_monitor(capital, risk_pct):
    st.title("Live Monitor")
    all_symbols = get_nifty50_symbols()
    symbols = st.multiselect("Symbols to monitor", all_symbols, default=all_symbols[:10], key="live_symbols")
    if st.button("Scan now", type="primary") and symbols:
        end = dt.date.today()
        start = end - dt.timedelta(days=365)
        data = load_universe(symbols, start, end)
        show_data_errors(data)

        monitor = LiveMonitor(capital=capital, risk_pct=risk_pct)
        monitor.scan(symbols, data)

        rows = []
        for sym, w in monitor.watch.items():
            gap = gap_status_display(w.gap)
            rows.append({
                "Symbol": sym, "State": w.state, "Decision": w.result.decision,
                "Grade": w.result.score.grade if w.result.score else "-",
                "Gap %": gap["gap_pct"], "Gap Direction": gap["direction"],
                "Gap Class": gap["classification"], "Gap Status": gap["status"],
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        top = monitor.top_setups()
        if top:
            st.subheader("Live A+/A signals")
            for w in top:
                st.code(format_signal_text(w.result), language=None)
        else:
            st.warning("NO A+ SETUP - NO TRADE")


def page_trade_history():
    st.title("Trade History")
    result = st.session_state.get("backtest_result")
    if result is None or not result.trades:
        st.info("No trades yet -- run a backtest first.")
        return
    df = pd.DataFrame([{
        "Symbol": t.symbol, "Entry Time": t.entry_time, "Entry": round(t.entry_price, 2),
        "SL": round(t.stop_loss, 2), "Target": round(t.target, 2), "Exit Time": t.exit_time,
        "Exit": round(t.exit_price, 2), "Reason": t.exit_reason, "R": round(t.actual_r, 2),
        "PnL": round(t.pnl, 2), "Grade": t.grade,
    } for t in result.trades])
    st.dataframe(df, use_container_width=True)


def page_charts():
    st.title("Charts / Screenshots")
    result = st.session_state.get("backtest_result")
    if result is None:
        st.info("Run a backtest first to generate an equity curve and trade chart.")
        return
    symbols = sorted({t.symbol for t in result.trades})
    if not symbols:
        st.warning("No trades to chart.")
        return
    symbol = st.selectbox("Symbol", symbols)
    if st.button("Generate screenshots"):
        end = dt.date.today()
        start = end - dt.timedelta(days=365 * 3)
        d = load_symbol_data(symbol, start, end)
        paths = generate_backtest_screenshots(symbol, d["1D"], result)
        for label, path in paths.items():
            st.subheader(label.replace("_", " ").title())
            st.image(str(path))


def page_risk_management(capital, risk_pct):
    st.title("Risk Management")
    st.write(f"Account Capital: Rs. {capital:,.2f}")
    st.write(f"Risk per trade: {risk_pct:.2f}% (Rs. {capital * risk_pct / 100:,.2f})")
    entry = st.number_input("Entry price", value=1000.0)
    sl = st.number_input("Stop-loss price", value=970.0)
    target = st.number_input("Target price", value=1080.0)
    from nifty_swing_bot.strategy.signal_engine import calculate_position_size

    qty, risk_amt = calculate_position_size(capital, risk_pct, entry, sl)
    rr = (target - entry) / (entry - sl) if entry > sl else float("nan")
    c1, c2, c3 = st.columns(3)
    c1.metric("Quantity", qty)
    c2.metric("Risk amount", f"Rs. {risk_amt:,.2f}")
    c3.metric("R:R", f"1:{rr:.2f}" if rr == rr else "n/a")
    st.write(f"Position value: Rs. {qty * entry:,.2f}")
    st.write(f"Max planned loss: Rs. {qty * (entry - sl):,.2f}")
    st.write(f"Expected profit: Rs. {qty * (target - entry):,.2f}")


def page_settings():
    st.title("Settings")
    st.write("Edit `nifty_swing_bot/config.py` (or set environment variables) to change these.")
    settings_snapshot = {
        "ACCOUNT_CAPITAL": config.ACCOUNT_CAPITAL,
        "RISK_PER_TRADE_PERCENT": config.RISK_PER_TRADE_PERCENT,
        "MAX_TRADES_PER_MONTH": config.MAX_TRADES_PER_MONTH,
        "MAX_TRADES_PER_STOCK_PER_MONTH": config.MAX_TRADES_PER_STOCK_PER_MONTH,
        "MIN_RISK_REWARD": config.MIN_RISK_REWARD,
        "SL_EXECUTION_MODE": config.SL_EXECUTION_MODE,
        "TP_EXECUTION_MODE": config.TP_EXECUTION_MODE,
        "ALLOW_SAME_CANDLE_ENTRY": config.ALLOW_SAME_CANDLE_ENTRY,
        "FVG_ENTRY_MODE": config.FVG_ENTRY_MODE,
        "PIVOT_LEFT": config.PIVOT_LEFT,
        "PIVOT_RIGHT": config.PIVOT_RIGHT,
        "GAP_RISK_FILTER": config.GAP_RISK_FILTER,
        "INTRADAY_DATA_SOURCE": config.INTRADAY_DATA_SOURCE,
        "INTRADAY_HISTORY_AVAILABLE_FROM": config.INTRADAY_HISTORY_AVAILABLE_FROM,
        "CORRELATION_CONTROL_ENABLED": config.CORRELATION_CONTROL_ENABLED,
    }
    st.json(settings_snapshot)
    st.warning(config.DISCLAIMER_RESEARCH)


def main():
    ctrl = sidebar_controls()
    page = ctrl["page"]
    capital, risk_pct = ctrl["capital"], ctrl["risk_pct"]

    if page == "Overview":
        page_overview()
    elif page == "NIFTY 50 Scanner":
        page_scanner(capital, risk_pct)
    elif page == "Liquidity Scanner":
        page_liquidity_scanner(capital, risk_pct)
    elif page == "Top A+ Setups":
        page_top_setups()
    elif page == "Selected Stock":
        page_selected_stock(capital, risk_pct)
    elif page == "Backtesting":
        page_backtesting(capital, risk_pct)
    elif page == "Gap Analysis":
        page_gap_analysis(capital, risk_pct)
    elif page == "Live Monitor":
        page_live_monitor(capital, risk_pct)
    elif page == "Trade History":
        page_trade_history()
    elif page == "Charts/Screenshots":
        page_charts()
    elif page == "Risk Management":
        page_risk_management(capital, risk_pct)
    elif page == "Settings":
        page_settings()
    elif page == "Agent Debate":
        debate_page.render(capital, risk_pct)
    elif page == "Debate Scanner":
        debate_dashboard.scanner(capital, risk_pct)
    elif page == "Debate Watchlist":
        debate_dashboard.watchlist(capital, risk_pct)
    elif page == "Debate Performance":
        debate_dashboard.performance()
    elif page == "Agent Settings":
        debate_dashboard.agent_settings()
    elif page == "Data Sources":
        debate_dashboard.data_sources()


if __name__ == "__main__":
    main()
