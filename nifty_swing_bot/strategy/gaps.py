"""
Sections 8-12 & 22: Gap-up/gap-down engine for Indian-market overnight gaps.

Nothing here ever treats a gap as an automatic liquidity sweep or an
automatic fill at a theoretical price (Sections 9-11) -- these are pure,
independently testable functions; the "wait for real confirmation" rule is
enforced by the signal engine using the same displacement/MSS/FVG chain it
uses for non-gap setups.
"""

from __future__ import annotations

from dataclasses import dataclass

from nifty_swing_bot import config


@dataclass
class GapInfo:
    prev_close: float
    open_price: float
    gap_pct: float
    direction: str          # "UP" | "DOWN" | "NONE"
    classification: str      # "NORMAL" | "SMALL" | "MODERATE" | "LARGE"


def classify_gap(abs_gap_pct: float, thresholds: dict = None) -> str:
    thresholds = thresholds or config.GAP_THRESHOLDS
    if abs_gap_pct < thresholds["NORMAL"]:
        return "NORMAL"
    if abs_gap_pct < thresholds["SMALL"]:
        return "SMALL"
    if abs_gap_pct < thresholds["MODERATE"]:
        return "MODERATE"
    return "LARGE"


def compute_gap(prev_close: float, open_price: float) -> GapInfo:
    if prev_close is None or prev_close <= 0:
        raise ValueError("prev_close must be a positive number")

    gap_pct = (open_price - prev_close) / prev_close * 100
    if gap_pct > 1e-9:
        direction = "UP"
    elif gap_pct < -1e-9:
        direction = "DOWN"
    else:
        direction = "NONE"

    return GapInfo(
        prev_close=prev_close,
        open_price=open_price,
        gap_pct=gap_pct,
        direction=direction,
        classification=classify_gap(abs(gap_pct)),
    )


def requires_full_reconfirmation(gap: GapInfo) -> bool:
    """Section 9/22: moderate/large gaps require complete post-gap
    confirmation (reclaim + displacement + MSS/CHOCH + FVG/OB + valid RR)
    before a setup can be accepted -- never a shortcut."""
    return gap.classification in ("MODERATE", "LARGE")


def gap_penalty_note(gap: GapInfo) -> str:
    """Human-readable reason string surfaced by the scoring engine (Section 22)."""
    notes = {
        "NORMAL": "Normal gap - no penalty.",
        "SMALL": "Small gap - negligible penalty.",
        "MODERATE": "Moderate gap - stronger post-gap confirmation required.",
        "LARGE": "Large gap - full post-gap confirmation required before acceptance.",
    }
    return notes[gap.classification]


def classify_sweep_quality(
    sweep_open: float,
    sweep_high: float,
    sweep_low: float,
    sweep_close: float,
    level_price: float,
    gapped_through: bool,
) -> str:
    """
    Section 7: classify a liquidity sweep as one of
    Valid sweep / Breakout / Strong rejection / Weak sweep / Gap-through liquidity.
    """
    if gapped_through:
        return "GAP_THROUGH_LIQUIDITY"

    body = abs(sweep_close - sweep_open)
    lower_wick = min(sweep_open, sweep_close) - sweep_low
    reclaimed = sweep_close > level_price

    if not reclaimed:
        return "BREAKOUT"  # kept trading below the level -- not a sweep, a breakdown
    if lower_wick >= body * 1.5:
        return "STRONG_REJECTION"
    if lower_wick >= body * 0.5:
        return "VALID_SWEEP"
    return "WEAK_SWEEP"


def entry_gap_status(
    entry_zone_low: float,
    entry_zone_high: float,
    open_price: float,
    bar_low: float,
    bar_high: float,
) -> str:
    """
    Section 10: gap-up entry rule for a bullish entry zone (FVG/OB).
    Returns "FILLED_AT_OPEN" | "FILLED_INTRADAY" | "MISSED" | "NOT_REACHED".
    A gap clean over the zone with no intrabar return is MISSED -- never a
    fake fill at the theoretical entry price.
    """
    if entry_zone_low <= open_price <= entry_zone_high:
        return "FILLED_AT_OPEN"
    if open_price > entry_zone_high:
        return "FILLED_INTRADAY" if bar_low <= entry_zone_high else "MISSED"
    return "FILLED_INTRADAY" if bar_high >= entry_zone_low else "NOT_REACHED"


def resolve_sl_execution(
    sl_price: float,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    mode: str = None,
) -> float:
    """
    Section 11: realistic stop-loss fill for a LONG position given the bar
    that breached the stop (bar_low <= sl_price). Never returns the
    theoretical sl_price when the bar opened through it.
    """
    mode = mode or config.SL_EXECUTION_MODE
    gapped_through = bar_open <= sl_price

    if mode == "NEXT_AVAILABLE_PRICE":
        return bar_open if gapped_through else sl_price
    if mode == "CONSERVATIVE":
        return bar_low
    if mode == "BAR_CLOSE":
        return bar_close
    raise ValueError(f"Unknown SL_EXECUTION_MODE: {mode}")


def resolve_tp_execution(
    tp_price: float,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    mode: str = None,
) -> float:
    """Section 41 TEST 4: realistic take-profit fill for a LONG position
    given the bar that reached/exceeded the target (bar_high >= tp_price)."""
    mode = mode or config.TP_EXECUTION_MODE
    gapped_through = bar_open >= tp_price

    if mode == "NEXT_AVAILABLE_PRICE":
        return bar_open if gapped_through else tp_price
    if mode == "CONSERVATIVE":
        return tp_price
    if mode == "BAR_CLOSE":
        return bar_close
    raise ValueError(f"Unknown TP_EXECUTION_MODE: {mode}")


def gap_bucket_for_trade(entry_gap: GapInfo | None) -> str:
    """Bucket label used by backtest gap statistics (Section 12)."""
    if entry_gap is None or entry_gap.direction == "NONE":
        return "NO_GAP"
    if entry_gap.direction == "UP":
        return "GAP_UP"
    return "GAP_DOWN"
