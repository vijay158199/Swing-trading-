"""
Section 4: Liquidity engine.

Builds a ranked pool of liquidity levels (swing highs/lows, previous-period
highs/lows, equal highs/lows) per timeframe, and tracks which levels have
been swept. Star ranking follows Section 4's table; equal-high/low
tolerance follows Section 6.

Everything here is timestamp-gated via `confirmed_at` so the same function
serves both the backtester (as_of walks forward bar by bar) and the live
engine (as_of == latest bar).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from nifty_swing_bot import config
from nifty_swing_bot.strategy import indicators
from nifty_swing_bot.strategy.swing import SwingPoint, detect_swings, swings_confirmed_by

# Buy-Side Liquidity sits above price (rests on highs); Sell-Side sits below (rests on lows).
SIDE_BY_KIND = {"high": "BSL", "low": "SSL"}

STAR_RANK = {
    ("1M", "SWING"): 5, ("1M", "PREV_PERIOD"): 5, ("1M", "EQUAL"): 5, ("1M", "TRENDLINE"): 5,
    ("1W", "SWING"): 5, ("1W", "PREV_PERIOD"): 4, ("1W", "EQUAL"): 5, ("1W", "TRENDLINE"): 5,
    ("1D", "SWING"): 4, ("1D", "PREV_PERIOD"): 4, ("1D", "EQUAL"): 4, ("1D", "TRENDLINE"): 3,
}
DEFAULT_STAR_RANK = 3


@dataclass
class LiquidityLevel:
    timeframe: str
    level_type: str       # SWING_HIGH/LOW, PREV_DAY_HIGH, EQUAL_HIGHS, ...
    side: str              # "SSL" | "BSL"
    price: float
    created_at: pd.Timestamp
    confirmed_at: pd.Timestamp
    star_rank: int
    source_indices: list = field(default_factory=list)
    swept: bool = False
    swept_at: pd.Timestamp | None = None
    sweep_price: float | None = None

    @property
    def id(self) -> str:
        return f"{self.timeframe}:{self.level_type}:{round(self.price, 2)}:{self.created_at}"


def _rank(timeframe: str, category: str) -> int:
    return STAR_RANK.get((timeframe, category), DEFAULT_STAR_RANK)


def build_swing_liquidity(df: pd.DataFrame, timeframe: str) -> list[LiquidityLevel]:
    swings = detect_swings(df, timeframe)
    levels = []
    for s in swings:
        side = SIDE_BY_KIND[s.kind]
        levels.append(
            LiquidityLevel(
                timeframe=timeframe,
                level_type=f"SWING_{s.kind.upper()}",
                side=side,
                price=s.price,
                created_at=s.bar_time,
                confirmed_at=s.confirmed_at,
                star_rank=_rank(timeframe, "SWING"),
                source_indices=[s.index],
            )
        )
    return levels


def build_previous_period_levels(df: pd.DataFrame, timeframe: str) -> list[LiquidityLevel]:
    """
    Previous Month/Week/Day High & Low.

    `df` must be the resampled (or daily) EOD frame for this timeframe,
    indexed by period-end timestamp. Row i's level becomes knowable at
    df.index[i] (its own close) and represents the "previous period" level
    for everything that happens strictly after df.index[i].
    """
    label = {"1M": "MONTH", "1W": "WEEK", "1D": "DAY"}.get(timeframe)
    if label is None or len(df) < 1:
        return []

    levels = []
    highs, lows = df["high"].to_numpy(), df["low"].to_numpy()
    for i, confirmed_at in enumerate(df.index):
        levels.append(
            LiquidityLevel(
                timeframe=timeframe,
                level_type=f"PREV_{label}_HIGH",
                side="BSL",
                price=float(highs[i]),
                created_at=confirmed_at,
                confirmed_at=confirmed_at,
                star_rank=_rank(timeframe, "PREV_PERIOD"),
                source_indices=[i],
            )
        )
        levels.append(
            LiquidityLevel(
                timeframe=timeframe,
                level_type=f"PREV_{label}_LOW",
                side="SSL",
                price=float(lows[i]),
                created_at=confirmed_at,
                confirmed_at=confirmed_at,
                star_rank=_rank(timeframe, "PREV_PERIOD"),
                source_indices=[i],
            )
        )
    return levels


def build_equal_highs_lows(
    df: pd.DataFrame,
    timeframe: str,
    tolerance_atr: float = None,
    tolerance_pct: float = None,
) -> list[LiquidityLevel]:
    """
    Section 6: group nearby confirmed swing highs (or lows) into equal-level
    liquidity pools using a configurable ATR- or percentage-based tolerance.
    Two swings are "equal" only if both conditions can be evaluated and at
    least one is satisfied; isolated swings never get labelled as equal.
    """
    tolerance_atr = tolerance_atr if tolerance_atr is not None else config.EQUAL_LEVEL_TOLERANCE_ATR
    tolerance_pct = tolerance_pct if tolerance_pct is not None else config.EQUAL_LEVEL_TOLERANCE_PERCENT

    atr_series = indicators.atr(df)
    swings = detect_swings(df, timeframe)
    levels = []

    for kind in ("high", "low"):
        pts = sorted([s for s in swings if s.kind == kind], key=lambda s: s.price)
        used = [False] * len(pts)
        for i, base in enumerate(pts):
            if used[i]:
                continue
            group = [base]
            group_idx = [i]
            base_atr = atr_series.iloc[base.index] if base.index < len(atr_series) else float("nan")
            for j in range(i + 1, len(pts)):
                if used[j]:
                    continue
                cand = pts[j]
                diff = abs(cand.price - base.price)
                atr_ok = pd.notna(base_atr) and diff <= base_atr * tolerance_atr
                pct_ok = diff <= base.price * (tolerance_pct / 100.0)
                if atr_ok or pct_ok:
                    group.append(cand)
                    group_idx.append(j)

            if len(group) >= 2:
                for k in group_idx:
                    used[k] = True
                avg_price = sum(g.price for g in group) / len(group)
                confirmed_at = max(g.confirmed_at for g in group)
                side = SIDE_BY_KIND[kind]
                levels.append(
                    LiquidityLevel(
                        timeframe=timeframe,
                        level_type=f"EQUAL_{'HIGHS' if kind == 'high' else 'LOWS'}",
                        side=side,
                        price=avg_price,
                        created_at=confirmed_at,
                        confirmed_at=confirmed_at,
                        star_rank=_rank(timeframe, "EQUAL"),
                        source_indices=[g.index for g in group],
                    )
                )
    return levels


def build_liquidity_pool(
    df: pd.DataFrame, timeframe: str, include_previous_period: bool = True
) -> list[LiquidityLevel]:
    """All liquidity levels for one timeframe: swings + previous-period + equal highs/lows."""
    pool = build_swing_liquidity(df, timeframe)
    pool += build_equal_highs_lows(df, timeframe)
    if include_previous_period:
        pool += build_previous_period_levels(df, timeframe)
    pool.sort(key=lambda lvl: lvl.confirmed_at)
    return pool


def levels_confirmed_by(pool: list[LiquidityLevel], as_of: pd.Timestamp) -> list[LiquidityLevel]:
    return [lvl for lvl in pool if lvl.confirmed_at <= as_of]


def mark_sweeps(
    pool: list[LiquidityLevel],
    price_df: pd.DataFrame,
    side: str,
) -> None:
    """
    Mark each level in `pool` as swept the first time `price_df` trades
    through it *after* the level was confirmed. Mutates the levels in place.
    side="SSL" checks price_df["low"] trading below; side="BSL" checks
    price_df["high"] trading above. `price_df` must be sorted by time.
    """
    # Plain arrays: a debate backtest checks thousands of levels per run.
    extremes = price_df["low" if side == "SSL" else "high"].to_numpy()
    for lvl in pool:
        if lvl.side != side or lvl.swept:
            continue
        start = price_df.index.searchsorted(lvl.confirmed_at, side="right")
        after = extremes[start:]
        breached = after < lvl.price if side == "SSL" else after > lvl.price
        if breached.any():
            first = start + int(breached.argmax())
            lvl.swept = True
            lvl.swept_at = price_df.index[first]
            lvl.sweep_price = float(extremes[first])


def nearest_unswept_ssl(
    pool: list[LiquidityLevel], as_of: pd.Timestamp, current_price: float
) -> LiquidityLevel | None:
    """Nearest confirmed, unswept Sell-Side Liquidity below current price -- the primary
    bullish sweep target (Section 3/7)."""
    candidates = [
        lvl
        for lvl in levels_confirmed_by(pool, as_of)
        if lvl.side == "SSL" and not lvl.swept and lvl.price < current_price
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda lvl: lvl.price)  # closest below price = highest of the SSLs


def next_bsl_target(
    pool: list[LiquidityLevel], as_of: pd.Timestamp, current_price: float
) -> LiquidityLevel | None:
    """Nearest confirmed Buy-Side Liquidity above current price -- the take-profit target
    (Section 26)."""
    candidates = [
        lvl
        for lvl in levels_confirmed_by(pool, as_of)
        if lvl.side == "BSL" and lvl.price > current_price
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda lvl: lvl.price)
