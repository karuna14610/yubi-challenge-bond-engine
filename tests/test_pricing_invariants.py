import random
from datetime import date, timedelta
from decimal import Decimal
import numpy as np
import pytest
from bondengine import (Bond, DayCount, price_from_yield, yield_from_price,
                        accrued_interest, risk_measures)
from bondengine.pricing import quote
from bondengine.reference import dirty_price_decimal
from bondengine.synthetic import make_bonds

S = date(2025, 6, 2)


def test_par_bond_prices_at_par_on_coupon_date():
    b = Bond("P", 0.06, 2, date(2020, 1, 15), date(2030, 1, 15))
    assert price_from_yield(b, date(2025, 1, 15), 0.06) == pytest.approx(100.0, abs=1e-10)
    assert accrued_interest(b, date(2025, 1, 15)) == 0.0


def test_closed_form_annuity_and_zero_coupon():
    b = Bond("A", 0.06, 2, date(2020, 1, 15), date(2030, 1, 15))
    d, i, n = 0.08, 0.04, 10   # settle 2025-01-15 -> 10 coupons left
    ref = 3 * (1 - (1 + i) ** -n) / i + 100 * (1 + i) ** -n
    assert price_from_yield(b, date(2025, 1, 15), d) == pytest.approx(ref, abs=1e-10)
    z = Bond("Z", 0.0, 2, date(2020, 1, 15), date(2030, 1, 15))
    assert price_from_yield(z, date(2025, 1, 15), 0.05) == pytest.approx(100 / 1.025 ** 10, abs=1e-10)
    assert risk_measures(z, date(2025, 1, 15), 0.05)["macaulay_duration"] == pytest.approx(5.0, abs=1e-10)


def test_clean_plus_accrued_is_dirty_and_accrued_bounded():
    for b, y in zip(*make_bonds(300, seed=3)):
        q = quote(b, S, y)
        assert q.clean + q.accrued == pytest.approx(q.dirty, abs=1e-12)
        assert 0 <= q.accrued <= b.regular_coupon() * (1 + 1e-12)


def test_price_strictly_decreasing_in_yield_and_convex():
    b = Bond("M", 0.07, 4, date(2021, 3, 1), date(2040, 3, 1), DayCount.ACT_ACT_ISDA)
    ys = np.linspace(-0.02, 0.30, 60)
    p = [price_from_yield(b, S, y) for y in ys]
    assert all(a > c for a, c in zip(p, p[1:]))
    sec = [p[i - 1] - 2 * p[i] + p[i + 1] for i in range(1, len(p) - 1)]
    assert all(s > 0 for s in sec)


def test_yield_price_roundtrip_over_random_bonds():
    bonds, ytms = make_bonds(500, seed=99)
    for b, y in zip(bonds, ytms):
        assert yield_from_price(b, S, price_from_yield(b, S, y)) == pytest.approx(y, abs=1e-10)


def test_exact_numerical_parity_with_decimal_oracle():
    """Float engine vs 60-digit Decimal oracle: relative error < 1e-12."""
    for b, y in zip(*make_bonds(400, seed=5)):
        got = price_from_yield(b, S, y, clean=False)
        ref = float(dirty_price_decimal(b, S, repr(y)))
        assert abs(got - ref) <= 1e-12 * abs(ref)


def test_risk_measures_match_finite_differences():
    b = Bond("R", 0.055, 2, date(2018, 9, 30), date(2038, 9, 30), DayCount.ACT_ACT_ISDA)
    y, h = 0.062, 1e-5
    p = lambda yy: price_from_yield(b, S, yy, clean=False)
    r = risk_measures(b, S, y)
    d1 = (p(y + h) - p(y - h)) / (2 * h)
    d2 = (p(y + h) - 2 * p(y) + p(y - h)) / h ** 2
    assert r["modified_duration"] == pytest.approx(-d1 / p(y), rel=1e-7)
    assert r["convexity"] == pytest.approx(d2 / p(y), rel=1e-4)
    assert r["dv01"] == pytest.approx(-d1 * 1e-4, rel=1e-7)
    assert r["price_yield_elasticity"] == pytest.approx(d1 * y / p(y), rel=1e-7)
    assert r["macaulay_duration"] == pytest.approx(r["modified_duration"] * (1 + y / 2), rel=1e-12)


def test_accrued_uses_each_conventions_day_count():
    for dc, expect in [(DayCount.THIRTY_360_US, 3.625 * 167 / 180),
                       (DayCount.ACT_ACT_ISDA, 3.625 * 169 / 182)]:
        b = Bond("C", 0.0725, 2, date(2020, 6, 15), date(2035, 6, 15), dc)
        assert accrued_interest(b, S) == pytest.approx(expect, abs=1e-12)


def test_short_first_coupon_stub_is_prorated():
    b = Bond("STUB", 0.08, 2, date(2025, 3, 1), date(2030, 1, 15))
    cf = b.cashflows(date(2025, 3, 1))
    assert cf[0][0] == date(2025, 7, 15)
    assert cf[0][1] < b.regular_coupon()
    assert b.accrued_interest(date(2025, 3, 1)) == 0.0


def test_leap_day_maturity_and_eom_bond():
    b = Bond("LEAP", 0.05, 2, date(2020, 2, 29), date(2028, 2, 29), DayCount.ACT_ACT_ISDA, eom=True)
    assert b.coupon_dates()[-1] == date(2028, 2, 29)
    assert all(d.day in (31, 30, 29, 28) for d in b.coupon_dates())
    assert price_from_yield(b, S, 0.05) > 0


def test_redemption_premium_and_negative_yield():
    b = Bond("N", 0.0, 1, date(2020, 1, 1), date(2030, 1, 1))
    assert price_from_yield(b, date(2025, 1, 1), -0.01) > 100.0   # negative-yield world
    assert yield_from_price(b, date(2025, 1, 1), 105.0) < 0


def test_invalid_inputs_raise_not_garbage():
    b = Bond("E", 0.05, 2, date(2020, 1, 1), date(2030, 1, 1))
    with pytest.raises(ValueError): price_from_yield(b, date(2030, 1, 1), 0.05)   # at maturity
    with pytest.raises(ValueError): price_from_yield(b, date(2019, 1, 1), 0.05)   # before issue
    with pytest.raises(ValueError): price_from_yield(b, S, -3.0)                  # y <= -f
    with pytest.raises(ValueError): yield_from_price(b, S, -5.0)
    with pytest.raises(ValueError): yield_from_price(b, S, 1e9)
    with pytest.raises(ValueError): Bond("X", 0.05, 3, date(2020, 1, 1), date(2030, 1, 1))
    with pytest.raises(ValueError): Bond("X", 0.05, 2, date(2030, 1, 1), date(2020, 1, 1))
    with pytest.raises(ValueError): Bond("X", -0.01, 2, date(2020, 1, 1), date(2030, 1, 1))


def test_last_period_bond_and_settle_day_before_maturity():
    b = Bond("L", 0.06, 2, date(2020, 1, 15), date(2025, 6, 15))
    p = price_from_yield(b, date(2025, 6, 14), 0.06)
    assert 99.0 < p < 101.0
