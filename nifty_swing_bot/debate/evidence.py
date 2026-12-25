"""Turns candles into a frozen, numbered evidence list.

The existing strategy package only detects bullish patterns. A bearish
pattern is the same pattern on a price chart turned upside down, so bearish
detection runs the same detectors on a reflected frame. Both sides therefore
share one rule set.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.data.cleaner import clean_ohlcv
from nifty_swing_bot.data.downloader import resample_to_weekly
from nifty_swing_bot.debate import market_data
from nifty_swing_bot.debate.models import (
    Evidence, Instrument, MarketDataError, Snapshot, Unavailable,
)
from nifty_swing_bot.strategy import displacement, fibonacci, fvg, indicators, liquidity, order_block
from nifty_swing_bot.strategy.structure import classify_structure, find_bullish_structure_break
from nifty_swing_bot.strategy.swing import detect_swings

DAILY_HISTORY_DAYS = 3 * 365
INTRADAY_HISTORY_DAYS = 28
MIN_BARS = 60
SWEEP_RECENT_BARS = 10
STRUCTURE_SWINGS = 12
ZONE_LOOKBACK = 120
RANGE_BARS = 60
VOLUME_BARS = 20
VOLUME_RATIO_THRESHOLD = 1.2
ENTRY_WINDOW = 3        # daily candles after a retest in which an entry may still trigger
TARGET_LEVELS = 3
YEAR_BARS, MONTH_BARS = 252, 21
STRENGTH_MARGIN = 0.10  # lead over the NIFTY 50 that counts as strength
PRICE_JUMP = 0.20       # an overnight move this large is almost always an unadjusted demerger or split
GOLDEN_RATIO = 0.618
TF_NAME = {"1W": "weekly", "1D": "daily", "15m": "15-minute"}

UNAVAILABLE = [
    Unavailable("news", "No news source is connected."),
    Unavailable("fundamentals", "No fundamentals source is connected."),
    Unavailable("delivery", "No delivery-percentage source is connected."),
    Unavailable("market_depth", "No bid/ask or market-depth feed is connected."),
    Unavailable("open_interest", "No open-interest or options source is connected."),
    Unavailable("fii_dii", "No FII/DII source is connected."),
    Unavailable("bulk_block_deals", "No bulk or block deal source is connected."),
]


def reflect(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Mirror prices around a level above the range; returns (frame, pivot)."""
    pivot = 2 * float(df["high"].max())
    out = df.copy()
    out["open"], out["close"] = pivot - df["open"], pivot - df["close"]
    out["high"], out["low"] = pivot - df["low"], pivot - df["high"]
    return out, pivot


def is_price_jump(daily: pd.DataFrame) -> pd.Series:
    return (daily["open"] / daily["close"].shift() - 1).abs() >= PRICE_JUMP


def completed_daily(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    close = pd.Timedelta(config.MARKET_CLOSE + ":00")
    return df[df.index + close <= as_of]


def completed_weekly(daily: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    weekly = resample_to_weekly(daily[["open", "high", "low", "close", "volume"]])
    close = pd.Timedelta(config.MARKET_CLOSE + ":00")
    return weekly[weekly.index + close <= as_of]


def _date(ts: pd.Timestamp, tf: str) -> str:
    return ts.strftime("%Y-%m-%d %H:%M") if tf == "15m" else ts.strftime("%Y-%m-%d")


class _Builder:
    def __init__(self, source: str):
        self.items: list[Evidence] = []
        self.source = source

    def add(self, prefix: str, category: str, side: str, tf: str, statement: str, data: dict,
            at: pd.Timestamp, kind: str = "computed", source: str | None = None) -> None:
        number = sum(e.id.startswith(prefix + "-") for e in self.items) + 1
        data = {k: round(v, 2) if isinstance(v, float) else v for k, v in data.items()}
        self.items.append(Evidence(
            id=f"{prefix}-{number}", category=category, side=side, timeframe=tf,
            statement=statement, data=data, source=source or self.source,
            observed_at=at.isoformat(), kind=kind,
        ))


def _structure_breaks(df: pd.DataFrame, swings: list, tf: str, flags: pd.DataFrame) -> list:
    """Every distinct upward structure break off the recent swing highs."""
    highs = [s for s in swings if s.kind == "high"][-STRUCTURE_SWINGS:]
    events = {}
    for s in highs:
        event = find_bullish_structure_break(df, swings, s.confirmed_at, tf, flagged=flags)
        if event:
            events[(event.timestamp, event.broken_price)] = event
    return sorted(events.values(), key=lambda e: e.timestamp)


def _retest(daily: pd.DataFrame, since: pd.Timestamp, low: float, high: float,
            bullish: bool) -> tuple[bool, pd.Timestamp | None]:
    """(first touch is recent or never happened, latest retest before the last candle).

    The last candle cannot be its own retest: entries need a later candle.
    """
    after = daily[daily.index > since]
    touches = after.index[(after["low"] <= high) & (after["high"] >= low)]
    window = daily.index[-(ENTRY_WINDOW + 1)]
    recent = [t for t in touches if window <= t < daily.index[-1]]
    fresh = len(touches) == 0 or touches[0] >= window
    closed_through = (after["close"] < low).any() if bullish else (after["close"] > high).any()
    return fresh and not closed_through, recent[-1] if recent else None


def _directional(b: _Builder, df: pd.DataFrame, tf: str, side: str, daily: pd.DataFrame) -> None:
    """Structure breaks, order blocks and fair value gaps for one side."""
    bullish = side == "bullish"
    frame, pivot = (df, 0.0) if bullish else reflect(df)

    def price(p: float) -> float:
        return p if bullish else pivot - p

    def zone(low: float, high: float) -> tuple[float, float]:
        return (low, high) if bullish else (pivot - high, pivot - low)

    name, letter = TF_NAME[tf], tf[-1].upper()
    swings = detect_swings(frame, tf)
    flags = displacement.compute_displacement_flags(frame)
    breaks = _structure_breaks(frame, swings, tf, flags)
    last = float(df["close"].iloc[-1])

    if breaks:
        ev = breaks[-1]
        level, close = price(ev.broken_price), price(ev.candle_close)
        verb = "above swing high" if bullish else "below swing low"
        disp = "with displacement" if ev.displacement_confirmed else "without displacement"
        b.add(f"{letter}-STRUCT", "structure_break", side, tf,
              f"Latest {side} {name} structure break is a {ev.event_type}: the "
              f"{_date(ev.timestamp, tf)} candle closed at {close:,.2f}, {verb} {level:,.2f}, {disp}.",
              {"event": ev.event_type, "level": level, "close": close,
               "displacement": ev.displacement_confirmed}, ev.timestamp)

    events = [
        displacement.DisplacementEvent(
            timeframe=tf, index=i, bar_time=frame.index[i],
            body_size=float(flags["body_size"].iloc[i]), atr=float(flags["atr"].iloc[i]),
            body_atr_ratio=0.0, volume=float(frame["volume"].iloc[i]),
            close_location=float(flags["close_loc"].iloc[i]), consecutive_count=1,
            direction="bullish")
        for i in range(max(0, len(frame) - ZONE_LOOKBACK), len(frame))
        if flags["is_displacement"].iloc[i]
    ]
    blocks = order_block.detect_bullish_order_blocks(frame, tf, events, breaks)
    zones = {(ob.time, ob.structure_break_time, *zone(ob.low, ob.high)) for ob in blocks}
    gaps = fvg.detect_bullish_fvgs(frame.iloc[-ZONE_LOOKBACK:], tf)
    fvg.mark_fvg_taps_and_fills(gaps, frame)
    gap_zones = {(g.created_at, g.created_at, *zone(g.low, g.high)) for g in gaps if not g.filled}

    # Retests are read on daily candles, except for 15-minute zones.
    touch_frame = df if tf == "15m" else daily
    for prefix, category, label, found in (
        ("OB", "order_block", "order block", zones),
        ("FVG", "fvg", "fair value gap", gap_zones),
    ):
        usable = []
        for at, since, low, high in found:
            if low >= last if bullish else high <= last:
                continue  # price already closed through it
            fresh, retest = _retest(touch_frame, since, low, high, bullish)
            if prefix == "FVG" or fresh:
                usable.append((at, low, high, retest))
        usable.sort(key=lambda z: abs((z[1] + z[2]) / 2 - last))
        for at, low, high, retest in usable[:2]:
            state = "unmitigated" if prefix == "OB" else "not fully filled"
            if retest is not None:
                state = f"was retested on {_date(retest, tf)}"
            else:
                state = f"is {state}"
            b.add(f"{letter}-{prefix}", category, side, tf,
                  f"{side.capitalize()} {name} {label} from {_date(at, tf)} spans "
                  f"{low:,.2f} to {high:,.2f} and {state}.",
                  {"low": low, "high": high,
                   "retested_at": retest.isoformat() if retest is not None else None}, at)


def _liquidity(b: _Builder, df: pd.DataFrame, tf: str) -> None:
    name, letter = TF_NAME[tf], tf[-1].upper()
    last_time, last = df.index[-1], float(df["close"].iloc[-1])
    pool = liquidity.build_liquidity_pool(df, tf)
    for side in ("SSL", "BSL"):
        liquidity.mark_sweeps(pool, df, side)
    recent = df.index[-SWEEP_RECENT_BARS]

    for side_code, side, label in (("SSL", "bullish", "Sell-side"), ("BSL", "bearish", "Buy-side")):
        sweeps = []
        for lvl in pool:
            if lvl.side == side_code and lvl.swept and lvl.swept_at >= recent:
                close = float(df.loc[lvl.swept_at, "close"])
                if close > lvl.price if side_code == "SSL" else close < lvl.price:
                    sweeps.append((lvl.swept_at, lvl.star_rank, lvl, close))
        if sweeps:
            at, _, lvl, close = max(sweeps, key=lambda s: (s[0], s[1]))
            back = "above" if side_code == "SSL" else "below"
            b.add(f"{letter}-SWEEP", "liquidity_sweep", side, tf,
                  f"{label} liquidity at {lvl.price:,.2f} was swept on {_date(at, tf)} (extreme "
                  f"{lvl.sweep_price:,.2f}) and that {name} candle closed back {back} it at {close:,.2f}.",
                  {"level": lvl.price, "extreme": lvl.sweep_price, "close": close}, at)

    ssl = liquidity.nearest_unswept_ssl(pool, last_time, last)
    bsl = liquidity.next_bsl_target([p for p in pool if not p.swept], last_time, last)
    for lvl, label, where in ((bsl, "buy-side", "above"), (ssl, "sell-side", "below")):
        if lvl:
            b.add(f"{letter}-POOL", "liquidity_pool", "neutral", tf,
                  f"Nearest unswept {name} {label} liquidity {where} price is {lvl.price:,.2f}.",
                  {"level": lvl.price, "pool_side": lvl.side}, lvl.confirmed_at)

    if tf == "15m":
        return
    # Targets use swing and equal highs and lows. The previous day's high and
    # low change every session, so they are too close and too weak to aim for.
    for side_code, label, where in (("BSL", "buy-side", "above"), ("SSL", "sell-side", "below")):
        levels = sorted({
            round(p.price, 2) for p in pool
            if p.side == side_code and not p.swept and not p.level_type.startswith("PREV")
            and (p.price > last if side_code == "BSL" else p.price < last)
        }, reverse=side_code == "SSL")[:TARGET_LEVELS]
        for level in levels:
            b.add(f"{letter}-TARGET", "liquidity_target", "neutral", tf,
                  f"Unswept {name} {label} liquidity from a swing or equal level sits {where} "
                  f"price at {level:,.2f}.", {"level": level, "pool_side": side_code}, last_time)


def _trend(b: _Builder, df: pd.DataFrame, tf: str, prefix: str = "", label: str = "Price",
           source: str | None = None) -> None:
    swings = detect_swings(df, tf)
    trend = classify_structure(swings, df.index[-1])
    if trend == "unknown":
        return
    highs = [s.price for s in swings if s.kind == "high"][-2:]
    lows = [s.price for s in swings if s.kind == "low"][-2:]
    b.add(f"{prefix or tf[-1].upper()}-TREND", "market_context" if prefix else "trend",
          trend if trend != "ranging" else "neutral", tf,
          f"{label} {TF_NAME[tf]} structure is {trend}: last two swing highs {highs[0]:,.2f} then "
          f"{highs[1]:,.2f}, last two swing lows {lows[0]:,.2f} then {lows[1]:,.2f}.",
          {"trend": trend, "high_1": highs[0], "high_2": highs[1], "low_1": lows[0], "low_2": lows[1]},
          df.index[-1], source=source)


def _indicators(b: _Builder, daily: pd.DataFrame, is_index: bool) -> None:
    at, close = daily.index[-1], float(daily["close"].iloc[-1])
    if len(daily) >= 200:
        ema = {n: float(daily["close"].ewm(span=n, adjust=False).mean().iloc[-1]) for n in (20, 50, 200)}
        side = ("bullish" if close > ema[20] > ema[50] else
                "bearish" if close < ema[20] < ema[50] else "neutral")
        b.add("D-EMA", "ema", side, "1D",
              f"Daily close {close:,.2f} against EMA20 {ema[20]:,.2f}, EMA50 {ema[50]:,.2f} "
              f"and EMA200 {ema[200]:,.2f}.",
              {"close": close, "ema20": ema[20], "ema50": ema[50], "ema200": ema[200]}, at)

    delta = daily["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().iloc[-1]
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().iloc[-1]
    rsi = float(100 * gain / (gain + loss)) if gain + loss else 50.0
    note = " (overbought)" if rsi >= 70 else " (oversold)" if rsi <= 30 else ""
    side = "bullish" if 55 <= rsi < 70 else "bearish" if 30 < rsi <= 45 else "neutral"
    b.add("D-RSI", "rsi", side, "1D", f"Daily RSI14 is {rsi:.1f}{note}.", {"rsi": rsi}, at)

    macd = daily["close"].ewm(span=12, adjust=False).mean() - daily["close"].ewm(span=26, adjust=False).mean()
    signal = float(macd.ewm(span=9, adjust=False).mean().iloc[-1])
    line = float(macd.iloc[-1])
    b.add("D-MACD", "macd", "bullish" if line > signal else "bearish", "1D",
          f"Daily MACD (12, 26, 9) is {line:,.2f} against a signal line of {signal:,.2f}.",
          {"macd": line, "signal": signal}, at)

    swings = detect_swings(daily, "1D")
    highs, lows = ([s for s in swings if s.kind == k] for k in ("high", "low"))
    if highs and lows and highs[-1].price > lows[-1].price:
        top, bottom = highs[-1], lows[-1]
        rising = bottom.bar_time < top.bar_time
        levels = fibonacci.calculate_fib_levels(bottom.price, top.price, [GOLDEN_RATIO])
        golden = levels.levels[GOLDEN_RATIO] if rising else bottom.price + top.price - levels.levels[GOLDEN_RATIO]
        b.add("D-FIB", "fibonacci", "neutral", "1D",
              f"The {GOLDEN_RATIO} retracement of the latest {'rising' if rising else 'falling'} swing "
              f"between {bottom.price:,.2f} and {top.price:,.2f} is {golden:,.2f}.",
              {"level": golden, "low": bottom.price, "high": top.price}, at)

    window = daily.iloc[-RANGE_BARS:]
    low, high = float(window["low"].min()), float(window["high"].max())
    position = (close - low) / (high - low) * 100
    zone = "discount" if position < 50 else "premium"
    b.add("D-RANGE", "premium_discount", "bullish" if zone == "discount" else "bearish", "1D",
          f"Price sits at {position:.0f}% of its {RANGE_BARS}-day range {low:,.2f} to {high:,.2f}, "
          f"in the {zone} half.", {"position_pct": position, "low": low, "high": high}, at)

    atr = float(indicators.atr(daily).iloc[-1])
    b.add("D-ATR", "volatility", "neutral", "1D",
          f"Daily ATR14 is {atr:,.2f}, or {atr / close * 100:.2f}% of price.",
          {"atr": atr, "atr_pct": atr / close * 100}, at)

    if is_index:
        return
    recent = daily.iloc[-VOLUME_BARS:]
    change = daily["close"].diff().iloc[-VOLUME_BARS:]
    up, down = float(recent["volume"][change > 0].sum()), float(recent["volume"][change < 0].sum())
    if up and down:
        ratio = up / down
        side = ("bullish" if ratio >= VOLUME_RATIO_THRESHOLD else
                "bearish" if ratio <= 1 / VOLUME_RATIO_THRESHOLD else "neutral")
        b.add("D-VOL", "volume", side, "1D",
              f"Over {VOLUME_BARS} sessions, volume on rising days was {ratio:.2f} times volume on "
              f"falling days. This is total traded volume and does not show who traded.",
              {"ratio": ratio, "up_volume": up, "down_volume": down}, at)


def _vwap(b: _Builder, bars: pd.DataFrame) -> None:
    session = bars[bars.index.date == bars.index[-1].date()]
    if not session["volume"].sum():
        return  # index candles carry no volume
    typical = (session["high"] + session["low"] + session["close"]) / 3
    vwap = float((typical * session["volume"]).sum() / session["volume"].sum())
    close = float(session["close"].iloc[-1])
    b.add("M-VWAP", "vwap", "bullish" if close > vwap else "bearish", "15m",
          f"The last 15-minute close {close:,.2f} compares with a session VWAP of {vwap:,.2f}, "
          f"estimated from 15-minute candles.", {"close": close, "vwap": vwap}, session.index[-1])


def _vix(b: _Builder, vix: pd.DataFrame) -> None:
    year = vix["close"].iloc[-250:]
    level = float(year.iloc[-1])
    rank = float((year < level).mean() * 100)
    b.add("MKT-VIX", "market_risk", "neutral", "1D",
          f"India VIX closed at {level:.2f}, higher than {rank:.0f}% of the last {len(year)} sessions.",
          {"vix": level, "percentile": rank}, vix.index[-1])


def _relative_strength(b: _Builder, daily: pd.DataFrame, nifty: pd.DataFrame) -> None:
    """12-month return against the NIFTY 50. The last month is skipped because it tends to reverse."""
    if min(len(daily), len(nifty)) <= YEAR_BARS or daily.index[-1] != nifty.index[-1]:
        return
    own, index = (float(df["close"].iloc[-1 - MONTH_BARS] / df["close"].iloc[-1 - YEAR_BARS] - 1)
                  for df in (daily, nifty))
    lead = own - index
    side = "bullish" if lead > STRENGTH_MARGIN else "bearish" if lead < -STRENGTH_MARGIN else "neutral"
    b.add("D-STRENGTH", "relative_strength", side, "1D",
          f"Over 12 months, leaving out the latest month, the stock returned {own * 100:.1f}% and the "
          f"NIFTY 50 {index * 100:.1f}%.",
          {"stock_pct": own * 100, "nifty_pct": index * 100, "lead_pct": lead * 100}, daily.index[-1])


def _records(df: pd.DataFrame) -> list[list]:
    return [[t.isoformat(), *map(float, row)] for t, row in
            zip(df.index, df[["open", "high", "low", "close", "volume"]].to_numpy())]


def build_snapshot(provider, instrument: Instrument, as_of: pd.Timestamp,
                   intraday: bool = False) -> Snapshot:
    """Fetch, validate and freeze the market data for one analysis."""
    now = pd.Timestamp.now(tz=config.MARKET_TZ)
    if as_of > now:
        raise MarketDataError("The analysis time is in the future.")
    end = as_of.date()
    start = end - dt.timedelta(days=DAILY_HISTORY_DAYS)
    notes: list[str] = []

    def load_daily(inst: Instrument) -> pd.DataFrame:
        cleaned, report = clean_ohlcv(provider.daily(inst, start, end), inst.symbol, "1D")
        if not report.is_clean:
            notes.append(report.summary())
        done = completed_daily(cleaned, as_of)
        jumps = done.index[is_price_jump(done)]
        if len(jumps):
            notes.append(f"{inst.symbol}: history before {jumps[-1].date()} was left out. The price jumped "
                         "overnight that day, which looks like an unadjusted corporate action.")
            done = done[done.index >= jumps[-1]]
        return done

    daily = load_daily(instrument)
    if len(daily) < MIN_BARS:
        raise MarketDataError(
            f"{instrument.symbol}: {len(daily)} completed daily candles, need {MIN_BARS}.")

    # The holiday list covers the current year only, so an older replay is
    # checked against weekends alone and says so.
    try:
        holidays = provider.holidays(instrument.exchange) if end.year == now.year else set()
        if end.year != now.year:
            notes.append("Holiday calendar not checked for a past year.")
    except MarketDataError as exc:
        holidays = set()
        notes.append(f"Holiday calendar unavailable: {exc}")
    expected = market_data.last_completed_session(as_of, holidays)
    last_date = daily.index[-1].date()
    stale = last_date < expected
    if stale:
        notes.append(f"Latest daily candle is {last_date}, but {expected} was expected.")

    frames = {"1W": completed_weekly(daily, as_of), "1D": daily}
    unavailable = list(UNAVAILABLE)
    if intraday:
        bars = provider.minutes(instrument, 15, end - dt.timedelta(days=INTRADAY_HISTORY_DAYS), end,
                                include_today=end == now.date())
        bars, report = clean_ohlcv(bars, instrument.symbol, "15m")
        if not report.is_clean:
            notes.append(report.summary())
        bars = bars[bars.index + pd.Timedelta(minutes=15) <= as_of]
        if len(bars) >= MIN_BARS:
            frames["15m"] = bars
        else:
            unavailable.append(Unavailable("intraday", "Too few 15-minute candles."))
    else:
        unavailable.append(Unavailable("intraday", "Intraday analysis was not requested."))

    b = _Builder(market_data.SOURCE)
    last = float(daily["close"].iloc[-1])
    b.add("D-CLOSE", "price", "neutral", "1D",
          f"Last completed daily close is {last:,.2f} on {last_date}.", {"close": last},
          daily.index[-1], kind="market_data")
    for tf, df in frames.items():
        if len(df) < 30:
            notes.append(f"Too few {TF_NAME[tf]} candles for structure analysis.")
            continue
        _trend(b, df, tf)
        _directional(b, df, tf, "bullish", daily)
        _directional(b, df, tf, "bearish", daily)
        _liquidity(b, df, tf)
    _indicators(b, daily, instrument.is_index)

    if "15m" in frames:
        _vwap(b, frames["15m"])
    try:
        vix = load_daily(market_data.INDIA_VIX)
        _vix(b, vix)
        frames["VIX_1D"] = vix
    except MarketDataError as exc:
        unavailable.append(Unavailable("market_risk", f"India VIX candles failed: {exc}"))

    if not instrument.is_index:
        try:
            nifty = load_daily(market_data.INDICES["NIFTY"])
            _trend(b, nifty, "1D", prefix="MKT", label="NIFTY 50")
            _relative_strength(b, daily, nifty)
            frames["NIFTY_1D"] = nifty
        except MarketDataError as exc:
            unavailable.append(Unavailable("market_context", f"NIFTY 50 candles failed: {exc}"))

    return Snapshot(
        instrument=instrument, as_of=as_of.isoformat(), fetched_at=now.isoformat(),
        last_price=last, last_price_at=daily.index[-1].isoformat(),
        data_status="stale" if stale else "current",
        delay_label="End-of-day candles, not a live quote",
        evidence=b.items, unavailable=unavailable, notes=notes,
        candles={tf: _records(df) for tf, df in frames.items()},
    )
