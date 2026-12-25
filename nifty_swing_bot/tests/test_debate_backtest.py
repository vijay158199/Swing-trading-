"""The debate backtest and the pages built around it. Prices are synthetic."""

import datetime as dt
import json

import pandas as pd
import pytest

from nifty_swing_bot.debate import backtest, dashboard, market_data
from nifty_swing_bot.debate.agents import make_engine
from nifty_swing_bot.debate.backtest import CachedMarketData, replay, simulate, summarise
from nifty_swing_bot.debate.evidence import build_snapshot
from nifty_swing_bot.debate.models import Decision, EntryZone, TradePlan
from nifty_swing_bot.debate.orchestrator import Orchestrator, engine_from
from nifty_swing_bot.debate.store import RunStore
from nifty_swing_bot.tests.test_debate import AS_OF, UP, FakeProvider, series

TZ = "Asia/Kolkata"


def bars(*rows, start="2026-01-05"):
    idx = pd.bdate_range(start, periods=len(rows), tz=TZ)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float).assign(volume=1.0)


# ---------------------------------------------------------------- one trade
@pytest.mark.parametrize("side, stop, target, rows, detail, exit_price, gross", [
    ("bullish", 95, 110, [(100, 102, 99, 101), (101, 111, 100, 110)], "Target", 110, 2.0),
    ("bearish", 105, 90, [(100, 101, 98, 99), (99, 100, 89, 90)], "Target", 90, 2.0),
    ("bullish", 95, 110, [(100, 111, 94, 100)], "Stop", 95, -1.0),         # both levels: the stop counts
    ("bearish", 105, 90, [(100, 106, 89, 100)], "Stop", 105, -1.0),
    ("bullish", 95, 110, [(100, 101, 99, 100), (92, 93, 91, 92)], "Stop", 92, -1.6),   # gap through the stop
    ("bearish", 105, 90, [(100, 101, 99, 100), (108, 109, 107, 108)], "Stop", 108, -1.6),
])
def test_simulated_exits(side, stop, target, rows, detail, exit_price, gross):
    o = simulate(side, stop, target, 5, bars(*rows), cost_pct=0.3)
    assert (o.status, o.detail, o.entry, o.exit, o.gross_r) == ("closed", detail, 100, exit_price, gross)
    assert o.net_r == pytest.approx(gross - 0.06)  # 0.3% of 100 against a risk of 5


def test_trades_that_do_not_count():
    flat = (100, 101, 99, 100)
    assert simulate("bullish", 95, 110, 5, bars()).status == "open"
    assert simulate("bullish", 95, 110, 5, bars(flat, flat)).status == "open"
    assert simulate("bullish", 101, 110, 5, bars(flat)).status == "skipped"
    assert simulate("bearish", 105, 100.5, 5, bars(flat)).status == "skipped"
    assert simulate("bullish", 95, 110, 5, bars(flat, (60, 61, 59, 60))).status == "void"
    late = simulate("bullish", 95, 110, 5, bars(*[flat] * 61))
    assert (late.status, late.detail) == ("closed", "Time limit")


# ---------------------------------------------------------------- replay
def decision(verdict, side="bullish", last=100.0):
    plan = TradePlan(side, EntryZone("Z", "1D", last, last), True, last, 0, last * 0.95, last * 1.10, None, 2.0, 1, 1, "")
    return Decision(verdict, side, 60, "", plan if verdict != "NO TRADE" else None, [], "", None, None, [], [], "rules")


def test_replay_debates_each_close_once_and_enters_the_next_day(monkeypatch):
    seen = []

    async def run(self, symbol, exchange, as_of):
        seen.append(as_of)
        price = float(UP["close"][:as_of].iloc[-1])
        return type("R", (), {"decision": decision("BUY", last=price)})

    monkeypatch.setattr(Orchestrator, "run", run)
    out = replay("RELIANCE", "NSE", dt.date(2026, 1, 1), dt.date(2026, 6, 30), FakeProvider(UP))
    trades = out["trades"]
    assert len(trades) > 1 and out["verdicts"] == {"BUY": len(seen)}
    for t, following in zip(trades, trades[1:]):
        assert t["entry_at"] > t["signal_at"]
        assert t["entry"] == round(float(UP.loc[pd.Timestamp(t["entry_at"]), "open"]), 2)
        assert following["signal_at"] >= t["exit_at"]  # one trade at a time


def test_the_debate_sees_nothing_after_its_own_close():
    daily = series([0.004, -0.004])
    cut = daily.index[350]
    changed = daily.copy()
    changed.loc[changed.index > cut, ["open", "high", "low", "close"]] *= 1.1
    as_of = cut + backtest.AFTER_CLOSE

    def evidence(frame):
        provider = CachedMarketData(FakeProvider(frame), cut.date(), daily.index[-1].date())
        return build_snapshot(provider, market_data.resolve("RELIANCE"), as_of).evidence

    assert evidence(daily) == evidence(changed)


def test_history_before_an_unadjusted_demerger_is_left_out():
    daily = UP.copy()
    daily.loc[daily.index[:300], ["open", "high", "low", "close"]] *= 2
    s = build_snapshot(FakeProvider(daily), market_data.resolve("TMPV"), AS_OF)
    assert len(s.candles["1D"]) == 200
    assert any("unadjusted corporate action" in n for n in s.notes)


def closed(net_r, month, side="bullish", **kw):
    return {"status": "closed", "net_r": net_r, "gross_r": net_r + 0.1, "side": side, "detail": "Target",
            "entry_at": f"2026-{month:02d}-02", "exit_at": f"2026-{month:02d}-09", "random_r": 0.0, **kw}


def result(trades):
    return {"symbol": "X", "verdicts": {"BUY": len(trades)}, "failed_gates": {}, "days_without_debate": {},
            "trades": trades}


def test_summary_numbers_and_wording():
    trades = [closed(r, m) for m, r in enumerate([2, -1, -1, 2, -1, -1, 2, -1], 1)]
    s = summarise([result([*trades, {"status": "open"}])])
    o = s["overall"]
    assert (o["trades"], o["win_rate"], o["total_r"], o["profit_factor"], o["max_drawdown_r"]) == (8, 37.5, 1, 1.2, 2)
    assert s["other_signals"] == {"open": 1}
    assert o["average_r_95"][0] < 0 < o["average_r_95"][1]
    assert dashboard.verdict_line(o).startswith("No edge is proven")
    losing = summarise([result([closed(-1, m) for m in range(1, 9)])])["overall"]
    assert "lost money" in dashboard.verdict_line(losing)
    few = summarise([result([closed(5, 1)])])["overall"]
    assert "too few" in dashboard.verdict_line(few)
    assert summarise([result([])])["overall"] is None


# ---------------------------------------------------------------- storage and pages
def test_store_round_trips(tmp_path, monkeypatch):
    for name in ("DEBATE_ENGINE", "DEBATE_MODEL", "DEBATE_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    store = RunStore(tmp_path / "t.db")
    store.watch("INFY", "NSE")
    store.watch("INFY", "NSE")
    assert store.watchlist() == [("INFY", "NSE")]
    store.unwatch("INFY", "NSE")
    assert store.watchlist() == []

    assert engine_from(store).name == "rules"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    store.save_settings("claude", "claude-opus-5-6", "high")
    engine = engine_from(store)
    assert (engine.name, engine.effort) == ("claude:claude-opus-5-6", "high")
    with pytest.raises(ValueError):
        make_engine("other")

    store.save_backtest(dt.date(2026, 1, 1), dt.date(2026, 6, 30), ["INFY"], 0.3, {"overall": None}, [closed(1, 1)])
    saved = store.backtests()[0]
    assert (saved["symbols"], saved["cost_pct"], saved["trades"][0]["net_r"]) == (["INFY"], 0.3, 1)


def test_saved_verdicts_are_followed_from_the_next_open():
    d = json.loads(json.dumps({"verdict": "BUY", "side": "bullish",
                               "plan": {"entry": 100, "stop_loss": 95, "target_1": 110}}))
    base = {"symbol": "RELIANCE", "exchange": "NSE", "engine": "rules", "decision": d}
    prices = bars((50, 51, 49, 50), (100, 112, 99, 111), start="2026-01-05")
    evening = {**base, "as_of": "2026-01-05T16:00:00+05:30"}
    before_open = {**base, "as_of": "2026-01-06T08:00:00+05:30"}
    waiting = {**evening, "decision": {**d, "verdict": "WAIT"}}
    rows = dashboard.track([evening, evening, before_open, waiting], FakeProvider(prices))
    assert [(r["Entry"], r["Status"], r["Detail"]) for r in rows] == [(100, "Closed", "Target")] * 2


def test_liquidity_row_measures_distance_in_atr():
    s = build_snapshot(FakeProvider(series([0.004, -0.004])), market_data.resolve("RELIANCE"), AS_OF)
    row = dashboard.liquidity_row(s, "1D")
    atr = next(e.data["atr"] for e in s.evidence if e.category == "volatility")
    assert row["Buy-side above"] > s.last_price
    assert row["Distance up (ATR)"] == round((row["Buy-side above"] - s.last_price) / atr, 2)
    assert row["Sell-side below"] is None or row["Sell-side below"] < s.last_price


@pytest.fixture
def app(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from nifty_swing_bot import config
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(market_data, "UpstoxMarketData", lambda: FakeProvider(UP))
    return AppTest.from_file("../app.py", default_timeout=60)


def open_page(app, name):
    app.run()
    app.sidebar.radio[0].set_value(name).run()
    assert not app.exception
    return app


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


@pytest.mark.parametrize("page", ["Overview", "Agent Debate", "Debate Scanner", "Debate Watchlist",
                                  "Debate Performance", "Agent Settings", "Data Sources"])
def test_pages_open_with_an_empty_database(app, page):
    open_page(app, page)


def test_scan_from_the_watchlist(app):
    open_page(app, "Debate Watchlist")
    click(app, "Add")
    click(app, "Debate the watchlist")
    assert app.dataframe[0].value["Latest verdict"][0] in dashboard.ORDER


def test_settings_are_saved(app):
    open_page(app, "Agent Settings")
    app.select_slider[0].set_value("low")
    click(app, "Save")
    assert RunStore().settings() == {"engine": "rules", "model": "claude-opus-5-6", "effort": "low"}


def test_performance_page_shows_a_saved_backtest(app):
    trades = [closed(r, m, symbol="INFY", signal_at="2026-01-01", entry=1.0, exit=2.0, stop_loss=0.5, target=2.0)
              for m, r in enumerate([2, -1, -1, 2, -1, -1, 2, -1], 1)]
    app.run()
    RunStore().save_backtest(dt.date(2026, 1, 1), dt.date(2026, 8, 30), ["INFY"], 0.3, summarise([result(trades)]), trades)
    open_page(app, "Debate Performance")
    assert app.metric[0].value == "8" and "No edge is proven" in app.info[0].value
