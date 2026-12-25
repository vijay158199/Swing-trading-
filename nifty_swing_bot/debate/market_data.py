"""Upstox candles, exchange holidays, and symbol lookup.

Upstox's usage policy limits its market data to the account holder's own
private use, so a site that shows it to other people needs a licensed vendor.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from nifty_swing_bot import config
from nifty_swing_bot.debate.models import Instrument, InstrumentError, MarketDataError

BASE_URL = "https://api.upstox.com"
SOURCE = "Upstox historical candle API v3"
SEED_FILE = Path(__file__).with_name("seed_instruments.csv")
COLUMNS = ["open", "high", "low", "close", "volume", "oi"]

INDICES = {
    "NIFTY": Instrument("NIFTY", "NIFTY 50", "NSE", "NSE_INDEX|Nifty 50", True),
    "BANKNIFTY": Instrument("BANKNIFTY", "NIFTY Bank", "NSE", "NSE_INDEX|Nifty Bank", True),
    "SENSEX": Instrument("SENSEX", "S&P BSE Sensex", "BSE", "BSE_INDEX|SENSEX", True),
}
INDIA_VIX = Instrument("INDIAVIX", "India VIX", "NSE", "NSE_INDEX|India VIX", True)
INDEX_ALIASES = {"NIFTY50": "NIFTY", "NIFTYBANK": "BANKNIFTY"}


def seed_symbols() -> dict[str, tuple[str, str]]:
    with SEED_FILE.open(encoding="utf-8") as fh:
        return {r["symbol"]: (r["name"], r["isin"]) for r in csv.DictReader(fh)}


def resolve(symbol: str, exchange: str = "NSE") -> Instrument:
    symbol = symbol.strip().upper()
    exchange = exchange.strip().upper()
    compact = symbol.replace(" ", "")
    index = INDICES.get(INDEX_ALIASES.get(compact, compact))
    if index:
        return index
    if exchange not in ("NSE", "BSE"):
        raise InstrumentError(f"{exchange} is not supported yet; use NSE or BSE.")
    row = seed_symbols().get(symbol)
    if row is None:
        raise InstrumentError(f"No instrument mapping for {symbol}.")
    name, isin = row
    return Instrument(symbol, name, exchange, f"{exchange}_EQ|{isin}")


class UpstoxMarketData:
    def __init__(self, token: str | None = None, session: requests.Session | None = None,
                 max_attempts: int = 3, backoff: float = 0.5):
        self.token = token if token is not None else os.environ.get("UPSTOX_ACCESS_TOKEN", "")
        self.session = session or requests.Session()
        self.max_attempts = max_attempts
        self.backoff = backoff

    def _get(self, path: str):
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        problem = ""
        for attempt in range(self.max_attempts):
            if attempt:
                time.sleep(self.backoff * 2 ** (attempt - 1))
            try:
                resp = self.session.get(BASE_URL + path, headers=headers, timeout=20)
            except (requests.ConnectionError, requests.Timeout) as exc:
                problem = f"network error: {type(exc).__name__}"
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                problem = f"HTTP {resp.status_code}"
                continue
            try:
                body = resp.json()
            except ValueError as exc:
                raise MarketDataError(f"Upstox sent a non-JSON reply (HTTP {resp.status_code})") from exc
            if resp.status_code != 200 or body.get("status") != "success":
                errors = body.get("errors") or [{}]
                raise MarketDataError(
                    f"Upstox refused the request (HTTP {resp.status_code}): "
                    f"{errors[0].get('message', 'no message')}"
                )
            return body["data"]
        raise MarketDataError(f"Upstox failed after {self.max_attempts} attempts: {problem}")

    @staticmethod
    def _frame(candles: list[list]) -> pd.DataFrame:
        if not candles:
            return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz=config.MARKET_TZ))
        df = pd.DataFrame(candles, columns=["timestamp", *COLUMNS])
        df.index = pd.to_datetime(df.pop("timestamp")).dt.tz_convert(config.MARKET_TZ)
        df = df.astype(float).sort_index()
        return df[~df.index.duplicated(keep="last")]

    def daily(self, instrument: Instrument, start: dt.date, end: dt.date) -> pd.DataFrame:
        key = quote(instrument.key, safe="")
        data = self._get(f"/v3/historical-candle/{key}/days/1/{end}/{start}")
        df = self._frame(data["candles"])
        # Some candles before 2020 are stamped 09:15 instead of midnight, and one day appears twice.
        df.index = df.index.normalize()
        return df[~df.index.duplicated(keep="last")]

    def minutes(self, instrument: Instrument, interval: int, start: dt.date, end: dt.date,
                include_today: bool) -> pd.DataFrame:
        key = quote(instrument.key, safe="")
        candles = self._get(
            f"/v3/historical-candle/{key}/minutes/{interval}/{end}/{start}")["candles"]
        if include_today:
            candles = candles + self._get(
                f"/v3/historical-candle/intraday/{key}/minutes/{interval}")["candles"]
        return self._frame(candles)

    def holidays(self, exchange: str) -> set[dt.date]:
        """Dates in the current calendar year on which `exchange` is closed."""
        return {
            dt.date.fromisoformat(h["date"])
            for h in self._get("/v2/market/holidays")
            if exchange in h.get("closed_exchanges", [])
        }


def last_completed_session(as_of: pd.Timestamp, holidays: set[dt.date]) -> dt.date:
    """Latest trading day whose close is at or before `as_of`."""
    close = dt.time.fromisoformat(config.MARKET_CLOSE)
    day = as_of.date()
    if as_of.time() < close:
        day -= dt.timedelta(days=1)
    while day.weekday() >= 5 or day in holidays:
        day -= dt.timedelta(days=1)
    return day
