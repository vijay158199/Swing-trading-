"""
Section 3 & 46: the core bullish ICT/SMC signal pipeline.

    HTF context -> Major SSL identified -> price approaches SSL -> SSL sweep
    -> bullish reclaim/rejection -> bullish displacement -> bullish MSS
    -> 4H FVG/OB/Breaker -> 1H confirmation (same-candle rule) -> entry
    -> SL below sweep/structure -> target next BSL -> RR >= 1:2 -> score

This module is the ONE place that pipeline lives. `backtest/engine.py` and
`live/monitor.py` both call `evaluate_symbol()` -- there is deliberately no
separate "simplified" backtest-only version (Section 27/47: same logic for
backtest and live).

`evaluate_symbol` never looks at any bar timestamped after `as_of` on the
timeframe it is reasoning about; every intermediate lookup is gated by
`confirmed_at <= as_of`, exactly like the underlying swing/liquidity/FVG
detectors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.strategy import (
    breaker as breaker_mod,
    displacement as displacement_mod,
    fibonacci as fib_mod,
    fvg as fvg_mod,
    gaps as gaps_mod,
    indicators,
    liquidity as liquidity_mod,
    order_block as ob_mod,
    scoring as scoring_mod,
    structure as structure_mod,
    swing as swing_mod,
    volume as volume_mod,
)

# ------------------------------------------------------------------
# Section 33: live/backtest state machine
# ------------------------------------------------------------------
STATES = [
    "WATCHLIST",
    "LIQUIDITY_NEAR",
    "SSL_SWEPT",
    "WAITING_FOR_MSS",
    "MSS_CONFIRMED",
    "WAITING_FOR_FVG",
    "ENTRY_READY",
    "ENTRY_TRIGGERED",
    "TARGET_HIT",
    "STOP_HIT",
    "ENTRY_MISSED",
    "SETUP_INVALIDATED",
]

SWEEP_LOOKBACK_BARS = 20          # how many recent daily bars may still be "actionable"
DISPLACEMENT_SEARCH_BARS = 10
MSS_SEARCH_BARS = 30
ENTRY_ZONE_SEARCH_BARS = 40       # bars on the entry timeframe to wait for a trigger


@dataclass
class TradeSetup:
    symbol: str
    entry: float
    stop_loss: float
    target: float
    risk_reward: float
    quantity: int
    risk_amount: float
    position_value: float
    max_planned_loss: float
    expected_profit: float


@dataclass
class SignalResult:
    symbol: str
    as_of: pd.Timestamp
    state: str
    decision: str                 # "TRADE" | "NO_TRADE" | "WATCHLIST"
    reasons: list = field(default_factory=list)
    setup: TradeSetup | None = None
    score: scoring_mod.ScoreBreakdown | None = None
    diagnostics: dict = field(default_factory=dict)

    @property
    def is_a_plus_or_a(self) -> bool:
        return self.score is not None and self.score.is_live_eligible


def calculate_position_size(
    capital: float, risk_pct: float, entry: float, stop_loss: float
) -> tuple[int, float]:
    """Section 24: quantity = risk_amount / abs(entry - stop_loss), rounded to
    whole shares. Returns (quantity, risk_amount)."""
    risk_amount = capital * (risk_pct / 100.0)
    per_share_risk = abs(entry - stop_loss)
    if per_share_risk <= 0:
        return 0, risk_amount
    quantity = math.floor(risk_amount / per_share_risk)
    return max(quantity, 0), risk_amount


def _no_trade(symbol, as_of, state, reasons, diagnostics=None) -> SignalResult:
    return SignalResult(
        symbol=symbol, as_of=as_of, state=state, decision="NO_TRADE",
        reasons=reasons, diagnostics=diagnostics or {},
    )


def evaluate_symbol(
    symbol: str,
    data: dict,
    as_of: pd.Timestamp,
    intraday_meta: dict | None = None,
    capital: float = None,
    risk_pct: float = None,
) -> SignalResult:
    """
    `data` must contain at least '1D'; '1W'/'1M' improve HTF context scoring
    and liquidity quality; '4H'/'1H' are required to reach ENTRY_READY/
    ENTRY_TRIGGERED -- if absent (Section 2A), the pipeline stops at
    MSS_CONFIRMED/WAITING_FOR_FVG and reports why, rather than faking
    intraday bars.
    """
    capital = capital if capital is not None else config.ACCOUNT_CAPITAL
    risk_pct = risk_pct if risk_pct is not None else config.RISK_PER_TRADE_PERCENT
    diagnostics: dict = {"intraday_meta": intraday_meta or {}}

    daily = data.get("1D")
    if daily is None or daily.empty:
        return _no_trade(symbol, as_of, "WATCHLIST", ["No daily data available."])

    daily = daily[daily.index <= as_of]
    if len(daily) < config.PIVOT_LEFT + config.PIVOT_RIGHT + 5:
        return _no_trade(symbol, as_of, "WATCHLIST", ["Insufficient daily history."])

    # ---- 1. HTF context -----------------------------------------------
    monthly = data.get("1M", pd.DataFrame())
    weekly = data.get("1W", pd.DataFrame())
    monthly = monthly[monthly.index <= as_of] if not monthly.empty else monthly
    weekly = weekly[weekly.index <= as_of] if not weekly.empty else weekly

    monthly_swings = swing_mod.detect_swings(monthly, "1M") if len(monthly) > 5 else []
    weekly_swings = swing_mod.detect_swings(weekly, "1W") if len(weekly) > 5 else []
    monthly_trend = structure_mod.classify_structure(monthly_swings, as_of) if monthly_swings else "unknown"
    weekly_trend = structure_mod.classify_structure(weekly_swings, as_of) if weekly_swings else "unknown"
    diagnostics["monthly_trend"] = monthly_trend
    diagnostics["weekly_trend"] = weekly_trend

    # Section 20: avoid strong uncontrolled bearish structure on BOTH HTFs
    # unless a valid reversal model (sweep + MSS, evaluated below) forms.
    # We do not hard-block here -- the sweep/MSS chain below IS that model.

    # ---- 2. Liquidity pool + SSL sweep detection -----------------------
    daily_pool = liquidity_mod.build_liquidity_pool(daily, "1D")
    weekly_pool = liquidity_mod.build_liquidity_pool(weekly, "1W") if len(weekly) > 5 else []
    monthly_pool = liquidity_mod.build_liquidity_pool(monthly, "1M") if len(monthly) > 5 else []
    full_pool = daily_pool + weekly_pool + monthly_pool

    liquidity_mod.mark_sweeps(full_pool, daily, side="SSL")
    liquidity_mod.mark_sweeps(full_pool, daily, side="BSL")

    recent_cutoff = daily.index[max(0, len(daily) - SWEEP_LOOKBACK_BARS)]
    swept_candidates = [
        lvl for lvl in full_pool
        if lvl.side == "SSL" and lvl.swept and lvl.swept_at is not None
        and recent_cutoff <= lvl.swept_at <= as_of
    ]
    if not swept_candidates:
        return _no_trade(
            symbol, as_of, "WATCHLIST",
            ["No recent Sell-Side Liquidity sweep found."], diagnostics,
        )

    swept_level = max(swept_candidates, key=lambda lvl: (lvl.star_rank, lvl.swept_at))
    diagnostics["swept_level"] = swept_level

    # ---- 3. Reclaim / rejection -----------------------------------------
    after_sweep = daily[daily.index > swept_level.swept_at]
    reclaim = after_sweep[after_sweep["close"] > swept_level.price]
    if reclaim.empty:
        return _no_trade(
            symbol, as_of, "SSL_SWEPT",
            [f"SSL swept at {swept_level.swept_at} but no reclaim above {swept_level.price:.2f} yet."],
            diagnostics,
        )
    reclaim_time = reclaim.index[0]

    sweep_window = daily[(daily.index >= swept_level.swept_at) & (daily.index <= reclaim_time)]
    sweep_low = float(sweep_window["low"].min())
    sweep_bar = daily.loc[swept_level.swept_at]
    prev_bar_idx = daily.index.get_loc(swept_level.swept_at)
    gapped_through = False
    entry_gap: gaps_mod.GapInfo | None = None
    if prev_bar_idx > 0:
        prev_close = float(daily["close"].iloc[prev_bar_idx - 1])
        entry_gap = gaps_mod.compute_gap(prev_close, float(sweep_bar["open"]))
        gapped_through = sweep_bar["open"] < swept_level.price
    sweep_quality = gaps_mod.classify_sweep_quality(
        float(sweep_bar["open"]), float(sweep_bar["high"]), float(sweep_bar["low"]),
        float(sweep_bar["close"]), swept_level.price, gapped_through,
    )
    diagnostics["sweep_quality"] = sweep_quality
    diagnostics["entry_gap"] = entry_gap

    if entry_gap is not None and gaps_mod.requires_full_reconfirmation(entry_gap):
        diagnostics.setdefault("notes", []).append(gaps_mod.gap_penalty_note(entry_gap))

    # ---- 4. Bullish displacement -----------------------------------------
    disp_events = displacement_mod.compute_displacement_flags(daily)
    displacement = displacement_mod.find_bullish_displacement_after(
        daily, "1D", swept_level.swept_at, max_bars_ahead=DISPLACEMENT_SEARCH_BARS
    )
    if displacement is None:
        return _no_trade(
            symbol, as_of, "SSL_SWEPT",
            ["SSL swept and reclaimed but no bullish displacement followed."], diagnostics,
        )
    diagnostics["displacement"] = displacement

    # ---- 5. MSS / CHOCH / BOS --------------------------------------------
    daily_swings = swing_mod.detect_swings(daily, "1D")
    mss = structure_mod.find_bullish_structure_break(
        daily, daily_swings, swept_level.swept_at, "1D",
        is_mss_context=True, max_bars_ahead=MSS_SEARCH_BARS,
    )
    if mss is None or mss.event_type != "MSS" or not mss.displacement_confirmed:
        return _no_trade(
            symbol, as_of, "WAITING_FOR_MSS",
            ["No confirmed bullish MSS with displacement after the sweep."], diagnostics,
        )
    diagnostics["mss"] = mss

    # ---- 6. 4H FVG / OB / Breaker -----------------------------------------
    four_h = data.get("4H", pd.DataFrame())
    one_h = data.get("1H", pd.DataFrame())
    intraday_available = not four_h.empty and not one_h.empty

    if not intraday_available:
        return SignalResult(
            symbol=symbol, as_of=as_of, state="MSS_CONFIRMED", decision="WATCHLIST",
            reasons=[
                "Daily MSS confirmed but 4H/1H data is unavailable "
                f"(source={intraday_meta.get('source') if intraday_meta else 'unavailable'}); "
                "cannot evaluate entry-zone confirmation without genuine intraday history."
            ],
            diagnostics=diagnostics,
        )

    four_h = four_h[four_h.index <= as_of]
    one_h = one_h[one_h.index <= as_of]
    four_h_after_mss = four_h[four_h.index > mss.timestamp]
    if four_h_after_mss.empty:
        return _no_trade(symbol, as_of, "MSS_CONFIRMED", ["No 4H bars yet after MSS confirmation."], diagnostics)

    four_h_disp = displacement_mod.compute_displacement_flags(four_h)
    four_h_disp_events = [
        displacement_mod.find_bullish_displacement_after(four_h, "4H", mss.timestamp, max_bars_ahead=len(four_h_after_mss))
    ]
    four_h_disp_events = [e for e in four_h_disp_events if e is not None]

    four_h_swings = swing_mod.detect_swings(four_h, "4H")
    four_h_structure_events = []
    ev = structure_mod.find_bullish_structure_break(four_h, four_h_swings, mss.timestamp, "4H", is_mss_context=False)
    if ev is not None:
        four_h_structure_events.append(ev)

    fvgs = fvg_mod.detect_bullish_fvgs(four_h, "4H")
    fvg_mod.mark_fvg_taps_and_fills(fvgs, four_h)
    candidate_fvgs = [g for g in fvgs if g.created_at > mss.timestamp and g.created_at <= as_of]

    order_blocks = ob_mod.detect_bullish_order_blocks(four_h, "4H", four_h_disp_events, four_h_structure_events)
    ob_mod.mark_mitigation(order_blocks, four_h)
    candidate_obs = [ob for ob in order_blocks if ob.created_at > mss.timestamp]

    breakers = breaker_mod.detect_bullish_breakers(four_h, "4H", order_blocks)
    breaker_mod.mark_retests(breakers, four_h)
    candidate_breakers = [b for b in breakers if b.confirmed and b.break_time > mss.timestamp]

    if not candidate_fvgs and not candidate_obs:
        return SignalResult(
            symbol=symbol, as_of=as_of, state="WAITING_FOR_FVG", decision="WATCHLIST",
            reasons=["MSS confirmed but no 4H FVG or Order Block has formed yet."],
            diagnostics=diagnostics,
        )

    zone_fvg = candidate_fvgs[0] if candidate_fvgs else None
    zone_ob = candidate_obs[0] if candidate_obs else None
    if zone_fvg is not None:
        zone_low, zone_high = zone_fvg.low, zone_fvg.high
        zone_created_at = zone_fvg.created_at
    else:
        zone_low, zone_high = zone_ob.low, zone_ob.high
        zone_created_at = zone_ob.created_at
    diagnostics["zone_fvg"] = zone_fvg
    diagnostics["zone_ob"] = zone_ob
    diagnostics["breakers"] = candidate_breakers

    # ---- 7. 1H confirmation with the same-candle execution rule (28A) ---
    entry_trigger = evaluate_same_candle_rule(one_h, zone_created_at, zone_low, zone_high)
    diagnostics["entry_trigger"] = entry_trigger

    if not entry_trigger["triggered"]:
        return SignalResult(
            symbol=symbol, as_of=as_of, state="ENTRY_READY", decision="WATCHLIST",
            reasons=["Entry zone formed; waiting for 1H price to tap the zone (next-candle rule, Section 28A)."],
            diagnostics=diagnostics,
        )

    entry_bar_time = entry_trigger["time"]
    fvg_mode = config.FVG_ENTRY_MODE
    entry_price = zone_fvg.entry_price(fvg_mode) if zone_fvg is not None else (zone_ob.mid())

    # ---- 8. Stop loss (Section 25) ---------------------------------------
    atr_series = indicators.atr(daily)
    atr_val = atr_series.iloc[-1] if not atr_series.empty and pd.notna(atr_series.iloc[-1]) else 0.0
    stop_loss = sweep_low - atr_val * config.SL_BUFFER_ATR

    # ---- 9. Target = next BSL, minimum RR (Section 26) -------------------
    target_level = liquidity_mod.next_bsl_target(full_pool, as_of, entry_price)
    if target_level is None:
        return _no_trade(
            symbol, as_of, "SETUP_INVALIDATED",
            ["No realistic Buy-Side Liquidity target above entry."], diagnostics,
        )
    target = target_level.price
    risk_per_share = entry_price - stop_loss
    if risk_per_share <= 0:
        return _no_trade(symbol, as_of, "SETUP_INVALIDATED", ["Invalid stop-loss (>= entry)."], diagnostics)
    reward_per_share = target - entry_price
    rr = reward_per_share / risk_per_share

    if rr < config.MIN_RISK_REWARD:
        return _no_trade(
            symbol, as_of, "SETUP_INVALIDATED",
            [f"RR {rr:.2f} below minimum {config.MIN_RISK_REWARD} -- REJECT TRADE (Section 26)."],
            diagnostics,
        )

    # ---- 10. Fibonacci / discount confluence (Section 18) ----------------
    leg_low = sweep_low
    leg_high = float(daily["high"].loc[swept_level.swept_at:reclaim_time].max())
    is_discount = False
    fib_confluence = False
    if leg_high > leg_low:
        fib = fib_mod.calculate_fib_levels(leg_low, leg_high)
        is_discount = fib.is_discount(entry_price)
        fib_confluence = fib_mod.has_confluence(fib, zone_low, zone_high)
    diagnostics["is_discount"] = is_discount
    diagnostics["fib_confluence"] = fib_confluence

    # ---- 11. Volume confirmation (Section 19) -----------------------------
    vol_df = volume_mod.compute_volume_metrics(daily)
    rel_vol = float(vol_df["relative_volume"].iloc[-1]) if pd.notna(vol_df["relative_volume"].iloc[-1]) else 1.0

    # ---- 12. Score (Section 21) --------------------------------------------
    score = scoring_mod.score_setup(
        rr=rr,
        monthly_bullish=(monthly_trend == "bullish"),
        weekly_bullish=(weekly_trend == "bullish"),
        star_rank=swept_level.star_rank,
        sweep_quality=sweep_quality,
        body_atr_ratio=displacement.body_atr_ratio,
        displacement_consecutive=displacement.consecutive_count,
        mss_event_type=mss.event_type,
        mss_displacement_confirmed=mss.displacement_confirmed,
        fvg_atr_normalized_size=zone_fvg.atr_normalized_size if zone_fvg else 0.0,
        fvg_has_confluence=fib_confluence,
        has_ob=zone_ob is not None,
        has_breaker=bool(candidate_breakers),
        is_discount=is_discount,
        fib_confluence=fib_confluence,
        relative_volume=rel_vol,
        gap=entry_gap,
    )
    if score is None:
        return _no_trade(symbol, as_of, "SETUP_INVALIDATED", ["RR below minimum at scoring stage."], diagnostics)

    # ---- 13. Position sizing (Section 24) ----------------------------------
    quantity, risk_amount = calculate_position_size(capital, risk_pct, entry_price, stop_loss)
    setup = TradeSetup(
        symbol=symbol,
        entry=entry_price,
        stop_loss=stop_loss,
        target=target,
        risk_reward=rr,
        quantity=quantity,
        risk_amount=risk_amount,
        position_value=quantity * entry_price,
        max_planned_loss=quantity * risk_per_share,
        expected_profit=quantity * reward_per_share,
    )

    decision = "TRADE" if score.is_live_eligible else "WATCHLIST"
    state = "ENTRY_TRIGGERED" if decision == "TRADE" else "ENTRY_READY"
    reasons = [f"Grade {score.grade} ({score.total:.1f}/100)."]
    if decision != "TRADE":
        reasons.append("Score below A/A+ threshold -- setup logged but not a live signal (Section 21).")

    return SignalResult(
        symbol=symbol, as_of=as_of, state=state, decision=decision,
        reasons=reasons, setup=setup, score=score, diagnostics=diagnostics,
    )


def evaluate_same_candle_rule(
    entry_df: pd.DataFrame,
    confirming_event_time: pd.Timestamp,
    zone_low: float,
    zone_high: float,
    allow_same_candle: bool = None,
) -> dict:
    """
    Section 28A: a confirmation event (MSS/CHOCH/FVG/OB formation) is only
    valid as of the CLOSE of the candle that produced it; the entry zone may
    only be evaluated starting the NEXT candle on `entry_df`. If the zone is
    touched intra-candle on the SAME candle as the confirming event, that
    does NOT count as a trigger.

    Returns {"triggered": bool, "index": int|None, "time": Timestamp|None}.
    """
    allow_same_candle = config.ALLOW_SAME_CANDLE_ENTRY if allow_same_candle is None else allow_same_candle

    confirming_positions = entry_df.index[entry_df.index >= confirming_event_time]
    if len(confirming_positions) == 0:
        return {"triggered": False, "index": None, "time": None}
    confirming_index = entry_df.index.get_loc(confirming_positions[0])

    start = confirming_index if allow_same_candle else confirming_index + 1
    for i in range(start, len(entry_df)):
        bar = entry_df.iloc[i]
        if bar["low"] <= zone_high and bar["high"] >= zone_low:
            return {"triggered": True, "index": i, "time": entry_df.index[i]}
    return {"triggered": False, "index": None, "time": None}


def format_signal_text(result: SignalResult, diagnostics: dict = None) -> str:
    """Section 43: human-readable final signal block."""
    d = diagnostics or result.diagnostics
    lines = [f"NIFTY 50 BULLISH SWING SIGNAL", f"Stock: {result.symbol}"]
    if result.score:
        lines.append(f"Score: {result.score.total:.0f}/100")
        lines.append(f"Grade: {result.score.grade}")
    lines.append(f"Monthly: {d.get('monthly_trend', 'unknown')}")
    lines.append(f"Weekly: {d.get('weekly_trend', 'unknown')}")
    if result.setup:
        s = result.setup
        lines += [
            f"Entry: {s.entry:.2f}",
            f"SL: {s.stop_loss:.2f}",
            f"Target: {s.target:.2f}",
            f"R:R: 1:{s.risk_reward:.2f}",
            f"Quantity: {s.quantity}",
        ]
    lines.append(f"Decision: {result.decision}")
    if result.decision == "NO_TRADE":
        lines.append("NO A+ SETUP - NO TRADE")
    for r in result.reasons:
        lines.append(f"- {r}")
    return "\n".join(lines)
