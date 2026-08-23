"""
Section 21: 0-100 stock/setup scoring and A+/A/B/Watchlist/Reject grading.

Section 26 already hard-rejects any setup with RR < 1:2 before scoring
runs, so a binary "RR >= 1:2 = full marks" rule would award full marks to
every setup that reaches this stage and never differentiate anything.
Instead the RR component is scaled by RR *magnitude* among setups that
already passed the gate (see config.RR_MAGNITUDE_POINTS).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from nifty_swing_bot import config
from nifty_swing_bot.strategy.gaps import GapInfo, gap_penalty_note, requires_full_reconfirmation


@dataclass
class ScoreBreakdown:
    components: dict
    rr_points: float
    total: float
    grade: str
    explanation: list = field(default_factory=list)

    @property
    def is_live_eligible(self) -> bool:
        return self.grade in config.MIN_LIVE_SIGNAL_GRADE


def rr_magnitude_points(rr: float) -> float:
    for lo, hi, pts in config.RR_MAGNITUDE_POINTS:
        if lo <= rr <= hi:
            return pts
    return config.RR_MAGNITUDE_POINTS[-1][2] if rr > config.RR_MAGNITUDE_POINTS[-1][1] else 0.0


def grade_for_score(score: float) -> str:
    for lo, hi, label in config.GRADE_BANDS:
        if lo <= score <= hi:
            return label
    return "REJECT"


# ---- component sub-scorers: each returns a value in [0, weight] ----------

def score_htf_context(monthly_bullish: bool, weekly_bullish: bool) -> float:
    w = config.SCORE_WEIGHTS["htf_context"]
    if monthly_bullish and weekly_bullish:
        return w
    if monthly_bullish or weekly_bullish:
        return w * 0.5
    return 0.0


def score_liquidity(star_rank: int) -> float:
    w = config.SCORE_WEIGHTS["liquidity_quality"]
    return w * {5: 1.0, 4: 0.75, 3: 0.5}.get(star_rank, 0.25)


def score_sweep(sweep_quality: str) -> float:
    w = config.SCORE_WEIGHTS["ssl_sweep"]
    return w * {
        "STRONG_REJECTION": 1.0,
        "VALID_SWEEP": 0.7,
        "WEAK_SWEEP": 0.35,
        "GAP_THROUGH_LIQUIDITY": 0.3,
        "BREAKOUT": 0.0,
    }.get(sweep_quality, 0.0)


def score_displacement(body_atr_ratio: float, consecutive_count: int) -> float:
    w = config.SCORE_WEIGHTS["displacement"]
    if body_atr_ratio != body_atr_ratio:  # NaN guard
        body_atr_ratio = 0.0
    strength = min(body_atr_ratio / (config.DISPLACEMENT_BODY_VS_ATR * 2), 1.0)
    bonus = min(0.15 * max(consecutive_count - 1, 0), 0.3)
    return w * min(strength + bonus, 1.0)


def score_mss(event_type: str, displacement_confirmed: bool) -> float:
    w = config.SCORE_WEIGHTS["mss_choch"]
    if event_type != "MSS" or not displacement_confirmed:
        return 0.0
    return w


def score_fvg(atr_normalized_size: float, has_confluence: bool) -> float:
    w = config.SCORE_WEIGHTS["fvg_4h"]
    if atr_normalized_size != atr_normalized_size:
        atr_normalized_size = 0.0
    size_score = min(atr_normalized_size, 1.0)
    return w * (0.6 * size_score + (0.4 if has_confluence else 0.0))


def score_ob_breaker(has_ob: bool, has_breaker: bool) -> float:
    w = config.SCORE_WEIGHTS["ob_breaker"]
    if has_breaker:
        return w
    if has_ob:
        return w * 0.6
    return 0.0


def score_discount_fibonacci(is_discount: bool, has_confluence: bool) -> float:
    w = config.SCORE_WEIGHTS["discount_fibonacci"]
    if is_discount and has_confluence:
        return w
    if is_discount or has_confluence:
        return w * 0.5
    return 0.0


def score_volume(relative_volume: float) -> float:
    w = config.SCORE_WEIGHTS["volume"]
    if relative_volume != relative_volume:
        relative_volume = 1.0
    if relative_volume >= config.VOLUME_SPIKE_MULTIPLIER:
        return w
    if relative_volume >= 1.0:
        return w * 0.5
    return 0.0


def score_setup(
    rr: float,
    monthly_bullish: bool,
    weekly_bullish: bool,
    star_rank: int,
    sweep_quality: str,
    body_atr_ratio: float,
    displacement_consecutive: int,
    mss_event_type: str,
    mss_displacement_confirmed: bool,
    fvg_atr_normalized_size: float,
    fvg_has_confluence: bool,
    has_ob: bool,
    has_breaker: bool,
    is_discount: bool,
    fib_confluence: bool,
    relative_volume: float,
    gap: GapInfo | None = None,
) -> ScoreBreakdown | None:
    """
    Full Section 21 scoring pipeline. Returns None (hard reject) if RR is
    below the Section 26 minimum -- callers must treat None as
    "NO A+ SETUP - NO TRADE", never as a score of zero.
    """
    if rr < config.MIN_RISK_REWARD:
        return None

    components = {
        "htf_context": score_htf_context(monthly_bullish, weekly_bullish),
        "liquidity_quality": score_liquidity(star_rank),
        "ssl_sweep": score_sweep(sweep_quality),
        "displacement": score_displacement(body_atr_ratio, displacement_consecutive),
        "mss_choch": score_mss(mss_event_type, mss_displacement_confirmed),
        "fvg_4h": score_fvg(fvg_atr_normalized_size, fvg_has_confluence),
        "ob_breaker": score_ob_breaker(has_ob, has_breaker),
        "discount_fibonacci": score_discount_fibonacci(is_discount, fib_confluence),
        "volume": score_volume(relative_volume),
    }
    rr_points = rr_magnitude_points(rr)
    total = round(sum(components.values()) + rr_points, 2)
    total = min(total, 100.0)
    grade = grade_for_score(total)

    explanation = [f"{k}: {v:.2f}/{config.SCORE_WEIGHTS[k]}" for k, v in components.items()]
    explanation.append(f"rr_magnitude: {rr_points:.2f}/2.0 (RR=1:{rr:.2f})")
    if gap is not None:
        explanation.append(gap_penalty_note(gap))
        if requires_full_reconfirmation(gap) and gap.classification == "LARGE":
            explanation.append("Large gap: only accepted because full post-gap confirmation chain passed.")

    return ScoreBreakdown(components=components, rr_points=rr_points, total=total, grade=grade, explanation=explanation)
