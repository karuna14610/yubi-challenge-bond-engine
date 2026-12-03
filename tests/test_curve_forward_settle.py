import math
import pytest
from datetime import date
from bondengine import Bond, DiscountCurve, clean_price_curve
from bondengine.daycount import year_fraction, DayCount


def test_forward_settlement_price_is_value_at_settle_not_at_valuation():
    """Zero-coupon bond on a flat curve, settled one year AFTER the curve date.
    Value at settle = 100*exp(-r*(T-1)); discounting all the way to the curve date gives 100*exp(-r*T)."""
    val = date(2025, 6, 2)
    settle = date(2026, 6, 2)
    r = 0.06
    curve = DiscountCurve(val, [1, 5, 10], [r, r, r])
    z = Bond("Z", 0.0, 1, date(2025, 1, 1), date(2030, 6, 2))
    T = year_fraction(val, date(2030, 6, 2), DayCount.ACT_365F)
    t1 = year_fraction(val, settle, DayCount.ACT_365F)
    expected = 100 * math.exp(-r * (T - t1))
    assert clean_price_curve(z, settle, curve) == pytest.approx(expected, rel=1e-12)
