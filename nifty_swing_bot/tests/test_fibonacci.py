import pytest

from nifty_swing_bot.strategy.fibonacci import calculate_fib_levels, has_confluence


def test_fib_levels_computed_correctly():
    fib = calculate_fib_levels(100, 200)
    assert fib.levels[0.5] == 150
    assert fib.levels[0.618] == pytest.approx(200 - 100 * 0.618)
    assert fib.equilibrium == 150


def test_is_discount_below_equilibrium():
    fib = calculate_fib_levels(100, 200)
    assert fib.is_discount(140) is True
    assert fib.is_discount(160) is False


def test_has_confluence_detects_overlap():
    fib = calculate_fib_levels(100, 200)
    assert has_confluence(fib, 148, 152) is True   # overlaps the 0.5 level (150)
    assert has_confluence(fib, 160, 170) is False


def test_invalid_leg_raises():
    with pytest.raises(ValueError):
        calculate_fib_levels(200, 100)
