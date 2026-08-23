"""
Simple alert sink for live signals. No SMS/email provider ships by default
(no credentials were supplied) -- alerts are logged and appended to a local
file so the dashboard's "Live Monitor" page can tail them. Swap
`_deliver()` for a real notifier (email/Telegram/webhook) once the user
supplies credentials in .env.
"""

from __future__ import annotations

import datetime as dt

from nifty_swing_bot import config
from nifty_swing_bot.strategy.signal_engine import SignalResult, format_signal_text
from nifty_swing_bot.utils import get_logger, safe_print

logger = get_logger(__name__)
ALERTS_LOG = config.REPORTS_DIR / "live_alerts.log"


def _deliver(text: str) -> None:
    safe_print(text)
    with open(ALERTS_LOG, "a", encoding="utf-8") as fh:
        fh.write(f"\n[{dt.datetime.now().isoformat()}]\n{text}\n")


def alert_on_signal(result: SignalResult) -> None:
    """Fire an alert only for genuine A+/A live-eligible trade signals -- never
    for WATCHLIST/NO_TRADE states, matching Section 33's ENTRY_TRIGGERED state."""
    if result.decision != "TRADE" or not result.is_a_plus_or_a:
        return
    logger.info("LIVE SIGNAL: %s grade=%s score=%.1f", result.symbol, result.score.grade, result.score.total)
    _deliver(format_signal_text(result))
