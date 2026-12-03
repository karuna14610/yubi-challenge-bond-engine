import math
import random
from datetime import date
import numpy as np
import pytest
from bondengine import (Bond, DayCount, DiscountCurve, Bid, build_book, par_coupon,
                        book_elasticity, key_rate_dv01, parallel_dv01,
                        price_from_yield, yield_from_price, xirr_yield, price_from_xirr)
from bondengine.bookbuilding import UndersubscribedError
from bondengine.xirr import periodic_to_effective, effective_to_periodic, periodic_to_continuous
from bondengine.curve import dirty_price_curve
from bondengine.synthetic import make_bonds

S = date(2025, 6, 2)


# ---------------- XIRR ----------------
def test_xirr_equals_street_yield_for_annual_act365_without_leap_days():
    b = Bond("X", 0.07, 1, date(2024, 3, 1), date(2027, 3, 1), DayCount.ACT_365F)
    settle = date(2025, 3, 1)
    p = price_from_yield(b, settle, 0.08)
    assert xirr_yield(b, settle, p) == pytest.approx(0.08, abs=1e-10)


def test_xirr_roundtrip_and_monotone_over_random_bonds():
    bonds, ytms = make_bonds(200, seed=31)
    for b, y in zip(bonds, ytms):
        p = price_from_yield(b, S, y)
        r = xirr_yield(b, S, p)
        assert price_from_xirr(b, S, r) == pytest.approx(p, abs=1e-8)
        assert xirr_yield(b, S, p + 1.0) < r


def test_semiannual_xirr_close_to_effective_annual_of_street_yield():
    b = Bond("S", 0.06, 2, date(2020, 1, 15), date(2030, 1, 15), DayCount.ACT_365F)
    settle = date(2025, 1, 15)
    y = 0.07
    r = xirr_yield(b, settle, price_from_yield(b, settle, y))
    assert abs(r - periodic_to_effective(y, 2)) < 1e-3
    assert r > y            # annual effective exceeds the semiannual nominal


def test_yield_basis_conversions_are_inverse_and_ordered():
    for f in (1, 2, 4, 12):
        for y in (0.0, 0.03, 0.0725, 0.18):
            e = periodic_to_effective(y, f)
            assert effective_to_periodic(e, f) == pytest.approx(y, abs=1e-12)
            assert periodic_to_continuous(y, f) <= y + 1e-12   # continuous <= nominal
            assert y <= e + 1e-12                              # nominal <= effective (equal when f=1)


def test_xirr_rejects_unsolvable_and_bad_prices():
    b = Bond("E", 0.05, 2, date(2020, 1, 1), date(2030, 1, 1))
    with pytest.raises(ValueError): xirr_yield(b, S, -1.0)
    with pytest.raises(ValueError): xirr_yield(b, S, 1e9)


# ---------------- Book-building ----------------
def _book(seed=0, n=40):
    rng = random.Random(seed)
    return [Bid(f"inv{i}", round(rng.uniform(0.07, 0.095), 4), float(rng.randint(1, 20) * 5)) for i in range(n)]


def test_cutoff_is_lowest_yield_that_covers_size():
    bids, size = _book(1), 300.0
    r = build_book(bids, size)
    assert r.demand_at_cutoff >= size
    below = sum(b.amount for b in bids if b.yield_ < r.cutoff_yield)
    assert below < size                                   # no lower cutoff would have worked
    assert r.oversubscription == pytest.approx(r.demand_at_cutoff / size)


def test_allocation_invariants():
    bids, size = _book(2), 300.0
    r = build_book(bids, size)
    assert math.fsum(r.allocations) == pytest.approx(size, abs=1e-9)
    for b, a in zip(bids, r.allocations):
        assert 0.0 <= a <= b.amount + 1e-12
        if b.yield_ < r.cutoff_yield:
            assert a == b.amount                          # strictly better bids fully filled
        if b.yield_ > r.cutoff_yield:
            assert a == 0.0                               # worse bids get nothing
    marginal = [a / b.amount for b, a in zip(bids, r.allocations) if b.yield_ == r.cutoff_yield]
    assert max(marginal) - min(marginal) < 1e-12          # pro-rata inside marginal tier


def test_book_result_independent_of_bid_order():
    bids = _book(3)
    r1 = build_book(bids, 250.0)
    perm = list(range(len(bids)))
    random.Random(9).shuffle(perm)
    r2 = build_book([bids[i] for i in perm], 250.0)
    assert r1.cutoff_yield == r2.cutoff_yield and r1.demand_at_cutoff == r2.demand_at_cutoff
    for new_pos, old_pos in enumerate(perm):
        assert r2.allocations[new_pos] == r1.allocations[old_pos] or \
            r2.allocations[new_pos] == pytest.approx(r1.allocations[old_pos], rel=1e-12)


def test_exactly_covered_and_tied_bids_and_undersubscription():
    bids = [Bid("a", 0.08, 50), Bid("b", 0.08, 50), Bid("c", 0.09, 100)]
    r = build_book(bids, 100.0)
    assert r.cutoff_yield == 0.08 and r.allocations == (50.0, 50.0, 0.0)
    with pytest.raises(UndersubscribedError): build_book(bids, 500.0)
    with pytest.raises(ValueError): build_book(bids, 0)
    with pytest.raises(ValueError): build_book([Bid("x", 0.08, -5)], 10)


def test_par_coupon_prices_at_par_and_equals_yield_on_coupon_date():
    b = Bond("N", 0.0, 2, date(2025, 6, 15), date(2035, 6, 15))
    c = par_coupon(b, date(2025, 6, 15), 0.0815)
    assert c == pytest.approx(0.0815, abs=1e-9)           # semiannual street yield = par coupon
    other = Bond("M", 0.0, 4, date(2025, 6, 15), date(2032, 6, 15), DayCount.ACT_360)
    c2 = par_coupon(other, date(2025, 6, 15), 0.09)
    from dataclasses import replace
    assert price_from_yield(replace(other, coupon_rate=c2), date(2025, 6, 15), 0.09) == pytest.approx(100.0, abs=1e-8)
    with pytest.raises(ValueError): par_coupon(b, date(2025, 6, 15), -0.5)


def test_book_elasticity_recovers_known_constant_elasticity():
    b = Bond("N", 0.08, 2, date(2025, 6, 15), date(2035, 6, 15))
    settle = date(2025, 6, 15)
    prices = np.linspace(96.0, 106.0, 25)
    e_true, A = -3.0, 1e6
    Q = A * prices ** e_true
    amounts = list(Q[:-1] - Q[1:]) + [Q[-1]]              # bid k has reservation price prices[k]
    bids = [Bid(f"i{k}", yield_from_price(b, settle, p), float(a)) for k, (p, a) in enumerate(zip(prices, amounts))]
    fit = book_elasticity(bids, b, settle)
    assert fit.elasticity == pytest.approx(e_true, abs=1e-6) and fit.r2 > 0.999999


# ---------------- Key-rate DV01 ----------------
def test_key_rate_dv01_sums_to_parallel_dv01_and_is_localised():
    curve = DiscountCurve(S, [0.5, 1, 2, 3, 5, 7, 10, 20], [0.058, 0.060, 0.062, 0.064, 0.066, 0.068, 0.07, 0.071])
    b = Bond("K", 0.07, 2, date(2022, 6, 15), date(2032, 6, 15))
    krd = key_rate_dv01(b, S, curve)
    total = sum(v for _, v in krd)
    assert total == pytest.approx(parallel_dv01(b, S, curve), rel=1e-6)
    assert total > 0
    assert krd[-1][1] == pytest.approx(0.0, abs=1e-9)     # 20y pillar is beyond maturity
    peak = max(krd, key=lambda x: x[1])[0]
    assert peak in (5, 7, 10)                             # risk concentrates near maturity


def test_flat_curve_parallel_dv01_matches_analytic_zero_coupon():
    r = 0.05
    curve = DiscountCurve(S, [1, 10], [r, r])
    z = Bond("Z", 0.0, 1, date(2025, 1, 1), date(2030, 6, 2))
    T = (date(2030, 6, 2) - S).days / 365.0
    expected = 100 * math.exp(-r * T) * T * 1e-4
    assert parallel_dv01(z, S, curve) == pytest.approx(expected, rel=1e-5)
