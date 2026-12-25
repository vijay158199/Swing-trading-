"""Round 1 on real exchange prices. Needs the network, so it is opt-in:

    DEBATE_LIVE=1 python -m pytest nifty_swing_bot/tests/test_debate_live.py
"""

import asyncio
import os

import pandas as pd
import pytest

from nifty_swing_bot.debate import market_data
from nifty_swing_bot.debate.agents import RulesEngine
from nifty_swing_bot.debate.orchestrator import Orchestrator
from nifty_swing_bot.debate.store import RunStore

pytestmark = pytest.mark.skipif(not os.environ.get("DEBATE_LIVE"), reason="set DEBATE_LIVE=1")


def run(tmp_path, symbol, exchange, date, **kw):
    o = Orchestrator(RulesEngine(), market_data.UpstoxMarketData(), RunStore(tmp_path / "t.db"))
    return asyncio.run(o.run_round_one(symbol, exchange, pd.Timestamp(f"{date} 16:00", tz="Asia/Kolkata"), **kw))


@pytest.mark.parametrize("symbol, exchange, bull, bear", [
    ("M&M", "NSE", "supported", "not_supported"),
    ("INFY", "NSE", "not_supported", "supported"),
    ("SBIN", "NSE", "weak", "weak"),
    ("SENSEX", "BSE", None, None),
    ("RELIANCE", "BSE", None, None),
])
def test_real_prices(tmp_path, symbol, exchange, bull, bear):
    r = run(tmp_path, symbol, exchange, "2026-06-30")
    assert r.status == "complete" and r.snapshot.last_price_at.startswith("2026-06-30")
    assert not r.bullish.rejected and not r.bearish.rejected
    if bull:
        assert (r.bullish.stance, r.bearish.stance) == (bull, bear)


def test_intraday_uses_only_closed_candles(tmp_path):
    s = run(tmp_path, "RELIANCE", "NSE", "2026-12-24", intraday=True).snapshot
    assert any(e.timeframe == "15m" for e in s.evidence)
    assert pd.Timestamp(s.candles["15m"][-1][0]) + pd.Timedelta(minutes=15) <= pd.Timestamp(s.as_of)
