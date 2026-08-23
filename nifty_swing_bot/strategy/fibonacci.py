"""
Section 18: Fibonacci / equilibrium levels for a bullish swing leg (low -> high).

Used only as *confluence* -- scoring.py never treats a Fibonacci touch alone
as an entry signal (Section 18 explicitly forbids that); it only boosts the
score when it lines up with an FVG/OB in the discount zone.
"""

from __future__ import annotations

from dataclasses import dataclass

from nifty_swing_bot import config


@dataclass
class FibLevels:
    swing_low: float
    swing_high: float
    levels: dict  # {0.5: price, 0.618: price, ...}
    equilibrium: float

    def is_discount(self, price: float) -> bool:
        """True if `price` sits below the 50% equilibrium of the leg (a discount, where
        bullish entries are preferred, Section 18)."""
        return price < self.equilibrium


def calculate_fib_levels(
    swing_low: float, swing_high: float, fib_ratios: list[float] = None
) -> FibLevels:
    if swing_high <= swing_low:
        raise ValueError("swing_high must be greater than swing_low")

    fib_ratios = fib_ratios if fib_ratios is not None else config.FIB_LEVELS
    leg = swing_high - swing_low
    levels = {ratio: swing_high - leg * ratio for ratio in fib_ratios}
    equilibrium = swing_high - leg * config.DISCOUNT_THRESHOLD

    return FibLevels(swing_low=swing_low, swing_high=swing_high, levels=levels, equilibrium=equilibrium)


def has_confluence(fib: FibLevels, zone_low: float, zone_high: float) -> bool:
    """True if an FVG/OB zone [zone_low, zone_high] overlaps any Fibonacci level."""
    return any(zone_low <= price <= zone_high for price in fib.levels.values())
