"""
Central configuration for the NIFTY 50 ICT/SMC bullish swing trading bot.

Every threshold in the strategy is configurable from here so behaviour can be
tuned without touching strategy code. Nothing in this file guarantees any
particular outcome -- it only controls how the engine measures and filters
setups.
"""

import os
from pathlib import Path

from dotenv import dotenv_values

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# Real environment variables win, and blank lines copied from .env.example are ignored.
for _key, _value in dotenv_values(BASE_DIR / ".env").items():
    if _value:
        os.environ.setdefault(_key, _value)

DATA_DIR = BASE_DIR / "data" / "cache"
DB_PATH = BASE_DIR / "database" / "nifty_swing_bot.db"
REPORTS_DIR = BASE_DIR / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"
EXPORTS_DIR = REPORTS_DIR / "exports"

for _p in (DATA_DIR, SCREENSHOTS_DIR, EXPORTS_DIR, DB_PATH.parent):
    _p.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# 2A. Data source & timeframe feasibility (CRITICAL - read Section 2A)
# ------------------------------------------------------------------
# "openchart"  -> 1-minute data resampled locally to 4H/1H (preferred, free)
# "broker_api" -> user-supplied broker historical API (Kite/Upstox/Angel One)
# "unavailable" -> no intraday source configured; 4H/1H stages are skipped
#                  and clearly reported as such. The engine NEVER silently
#                  fakes 4H/1H bars by resampling daily candles.
INTRADAY_DATA_SOURCE = os.environ.get("INTRADAY_DATA_SOURCE", "openchart")

# Set at runtime by data/intraday_downloader.py once the source is queried.
# Kept here as a documented default / fallback only.
INTRADAY_HISTORY_AVAILABLE_FROM = os.environ.get(
    "INTRADAY_HISTORY_AVAILABLE_FROM", None
)

# Indian cash-market session, used to anchor 4H/1H resampling boundaries.
MARKET_OPEN = "09:15"
MARKET_CLOSE = "15:30"
MARKET_TZ = "Asia/Kolkata"

# ------------------------------------------------------------------
# 1. Trading objective
# ------------------------------------------------------------------
DIRECTION = "LONG_ONLY"
TARGET_TRADES_PER_MONTH_MIN = 4
TARGET_TRADES_PER_MONTH_MAX = 5

# ------------------------------------------------------------------
# 2. Multi-timeframe structure
# ------------------------------------------------------------------
TIMEFRAMES = ["1M", "1W", "1D", "4H", "1H"]
HTF_CONTEXT_TIMEFRAMES = ["1M", "1W"]
SETUP_TIMEFRAME = "1D"
ENTRY_ZONE_TIMEFRAME = "4H"
ENTRY_REFINEMENT_TIMEFRAME = "1H"

# ------------------------------------------------------------------
# 5. Swing detection (confirmed pivot logic)
# ------------------------------------------------------------------
PIVOT_LEFT = 2
PIVOT_RIGHT = 2

# ------------------------------------------------------------------
# 6. Equal high / low tolerance
# ------------------------------------------------------------------
EQUAL_LEVEL_TOLERANCE_ATR = 0.10          # difference <= ATR * tolerance
EQUAL_LEVEL_TOLERANCE_PERCENT = 0.05      # or percentage-based tolerance

# ------------------------------------------------------------------
# 8-12. Gap engine
# ------------------------------------------------------------------
GAP_THRESHOLDS = {
    "NORMAL": 0.5,      # < 0.5%
    "SMALL": 1.0,       # 0.5% - 1.0%
    "MODERATE": 2.0,    # 1.0% - 2.0%
    # > 2.0% => LARGE
}
GAP_RISK_FILTER = True

# ------------------------------------------------------------------
# 11. Stop-loss execution model
# ------------------------------------------------------------------
# "NEXT_AVAILABLE_PRICE" -> fill at the next tradable price after SL breach
#                            (gap open if the gap breaches SL)
# "CONSERVATIVE"          -> assume the worst executable price in the bar
# "BAR_CLOSE"              -> fill at the close of the breaching bar
SL_EXECUTION_MODE = "NEXT_AVAILABLE_PRICE"

# TP execution model, mirrors the SL modes (Section 41 TEST 4).
TP_EXECUTION_MODE = "NEXT_AVAILABLE_PRICE"

# ------------------------------------------------------------------
# 13. Displacement
# ------------------------------------------------------------------
DISPLACEMENT_BODY_VS_AVG_BODY = 1.5   # body_size >= average_body * 1.5
DISPLACEMENT_BODY_VS_ATR = 1.5        # body_size >= ATR * 1.5
DISPLACEMENT_MIN_CLOSE_LOCATION = 0.70  # close location >= 70% of range
DISPLACEMENT_LOOKBACK = 20            # bars used for average body / ATR

# ------------------------------------------------------------------
# 15. FVG
# ------------------------------------------------------------------
FVG_ENTRY_MODE = "50_PERCENT"  # "50_PERCENT" | "BELOW_50_PERCENT" | "FULL_ZONE"

# ------------------------------------------------------------------
# 18. Fibonacci / equilibrium
# ------------------------------------------------------------------
FIB_LEVELS = [0.50, 0.618, 0.705, 0.786]
DISCOUNT_THRESHOLD = 0.50  # below 50% of the leg = discount

# ------------------------------------------------------------------
# 19. Volume
# ------------------------------------------------------------------
VOLUME_SMA_PERIOD = 20
VOLUME_SPIKE_MULTIPLIER = 1.5

# ------------------------------------------------------------------
# 21. Stock scoring
# ------------------------------------------------------------------
SCORE_WEIGHTS = {
    "htf_context": 15,
    "liquidity_quality": 15,
    "ssl_sweep": 15,
    "displacement": 15,
    "mss_choch": 15,
    "fvg_4h": 10,
    "ob_breaker": 5,
    "discount_fibonacci": 5,
    "volume": 3,
    # rr_magnitude scaled separately (max 2 pts), see strategy/scoring.py
}
RR_MAGNITUDE_POINTS = [
    (2.0, 2.4, 0.5),
    (2.5, 2.9, 1.0),
    (3.0, 3.9, 1.5),
    (4.0, float("inf"), 2.0),
]
GRADE_BANDS = [
    (90, 100, "A+"),
    (80, 89, "A"),
    (70, 79, "B"),
    (60, 69, "WATCHLIST"),
    (0, 59, "REJECT"),
]
MIN_LIVE_SIGNAL_GRADE = ("A+", "A")

# ------------------------------------------------------------------
# 23. Trade frequency
# ------------------------------------------------------------------
MAX_TRADES_PER_MONTH = 5
MAX_TRADES_PER_STOCK_PER_MONTH = 1

# ------------------------------------------------------------------
# 24. Risk management
# ------------------------------------------------------------------
ACCOUNT_CAPITAL = float(os.environ.get("ACCOUNT_CAPITAL", 20000))
RISK_PER_TRADE_PERCENT = float(os.environ.get("RISK_PER_TRADE_PERCENT", 1.0))

# ------------------------------------------------------------------
# 25. Stop loss
# ------------------------------------------------------------------
SL_BUFFER_ATR = 0.2

# ------------------------------------------------------------------
# 26. Take profit / minimum RR
# ------------------------------------------------------------------
MIN_RISK_REWARD = 2.0

# ------------------------------------------------------------------
# 27. Backtest window
# ------------------------------------------------------------------
BACKTEST_YEARS_MIN = 3
BACKTEST_YEARS_MAX = 5
BACKTEST_START_DATE = os.environ.get("BACKTEST_START_DATE", None)  # "YYYY-MM-DD"
BACKTEST_END_DATE = os.environ.get("BACKTEST_END_DATE", None)

# ------------------------------------------------------------------
# 28A. Same-candle execution rule (CRITICAL)
# ------------------------------------------------------------------
# A confirmation event is only valid as of the CLOSE of the candle that
# produced it. Entry may only be evaluated starting the NEXT candle on the
# entry timeframe. Keep this False -- allowing same-candle entries makes
# backtests optimistic in a way that cannot be replicated live.
ALLOW_SAME_CANDLE_ENTRY = False

# ------------------------------------------------------------------
# 42. Correlation control
# ------------------------------------------------------------------
CORRELATION_CONTROL_ENABLED = True
CORRELATION_LOOKBACK_DAYS = 90
CORRELATION_THRESHOLD = 0.75

# ------------------------------------------------------------------
# 45. Overfitting guardrails
# ------------------------------------------------------------------
WALK_FORWARD_SPLIT = 0.7  # fraction of the backtest window used in-sample

# ------------------------------------------------------------------
# Disclaimers (Section 30 / 47) -- surfaced verbatim in dashboard/reports
# ------------------------------------------------------------------
DISCLAIMER_BACKTEST = "HISTORICAL BACKTEST RESULT - NOT A GUARANTEE OF FUTURE PERFORMANCE"
DISCLAIMER_RESEARCH = (
    "This is a research and signal-generation system. It does NOT guarantee "
    "profits or any winning percentage."
)

# ------------------------------------------------------------------
# 38A. Windows console output safety
# ------------------------------------------------------------------
CONSOLE_SAFE_ASCII = True
