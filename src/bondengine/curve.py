"""Market-data layer: zero curve, curve-based pricing, z-spread."""
from __future__ import annotations
from datetime import date
from typing import Sequence
import math

from .bond import Bond
from .daycount import DayCount, year_fraction


class DiscountCurve:
    """Continuously-compounded zero curve; linear in (z*t) = log-linear DF.

    Flat-zero extrapolation outside pillars. Pillar times in ACT/365F years.
    """

    def __init__(self, valuation: date, tenors: Sequence[float], zeros: Sequence[float]):
        if len(tenors) != len(zeros) or not tenors:
            raise ValueError("tenors/zeros must be same non-zero length")
        if any(b <= a for a, b in zip(tenors, tenors[1:])) or tenors[0] <= 0:
            raise ValueError("tenors must be strictly increasing and positive")
        self.valuation = valuation
        self.t = list(map(float, tenors))
        self.z = list(map(float, zeros))
        self._lndf = [-z * t for z, t in zip(self.z, self.t)]

    def df(self, t: float) -> float:
        if t <= 0:
            return 1.0
        if t <= self.t[0]:
            return math.exp(-self.z[0] * t)
        if t >= self.t[-1]:
            return math.exp(-self.z[-1] * t)
        lo, hi = 0, len(self.t) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.t[mid] <= t:
                lo = mid
            else:
                hi = mid
        w = (t - self.t[lo]) / (self.t[hi] - self.t[lo])
        return math.exp((1 - w) * self._lndf[lo] + w * self._lndf[hi])

    def df_date(self, d: date) -> float:
        return self.df(year_fraction(self.valuation, d, DayCount.ACT_365F))


def dirty_price_curve(bond: Bond, settle: date, curve: DiscountCurve, z_spread: float = 0.0) -> float:
    """Value AT SETTLEMENT: sum CF * DF(valuation->pay) / DF(valuation->settle) * exp(-s*t)."""
    t_settle = year_fraction(curve.valuation, settle, DayCount.ACT_365F)
    base = curve.df(t_settle)
    total = 0.0
    for d, amt in bond.cashflows(settle):
        t = year_fraction(settle, bond.payment_date(d), DayCount.ACT_365F)
        total += amt * curve.df(t_settle + t) / base * math.exp(-z_spread * t)
    return total


def clean_price_curve(bond: Bond, settle: date, curve: DiscountCurve, z_spread: float = 0.0) -> float:
    return dirty_price_curve(bond, settle, curve, z_spread) - bond.accrued_interest(settle)


def solve_z_spread(bond: Bond, settle: date, curve: DiscountCurve, clean_price: float,
                   tol: float = 1e-12) -> float:
    """Bisection on continuously-compounded spread; price is strictly decreasing in s."""
    target = clean_price + bond.accrued_interest(settle)
    lo, hi = -0.10, 1.0
    f = lambda s: dirty_price_curve(bond, settle, curve, s) - target
    if f(lo) < 0 or f(hi) > 0:
        raise ValueError("price outside solvable z-spread range [-10%, 100%]")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def key_rate_dv01(bond: Bond, settle: date, curve: DiscountCurve, bump: float = 1e-4) -> list:
    """Central-difference price change (per +1bp) from bumping each curve pillar alone.

    Returns [(tenor_years, dv01), ...]. Because the curve is linear in z*t, bumping every
    pillar by the same amount is exactly a parallel shift, so sum(KR-DV01) ~ parallel DV01.
    """
    def rebuilt(i, h):
        z = list(curve.z)
        z[i] += h
        return DiscountCurve(curve.valuation, curve.t, z)
    out = []
    for i, tenor in enumerate(curve.t):
        up = dirty_price_curve(bond, settle, rebuilt(i, bump))
        dn = dirty_price_curve(bond, settle, rebuilt(i, -bump))
        out.append((tenor, (dn - up) / 2.0 * (1e-4 / bump)))
    return out


def parallel_dv01(bond: Bond, settle: date, curve: DiscountCurve, bump: float = 1e-4) -> float:
    shift = lambda h: DiscountCurve(curve.valuation, curve.t, [z + h for z in curve.z])
    return (dirty_price_curve(bond, settle, shift(-bump)) - dirty_price_curve(bond, settle, shift(bump))) / 2.0 * (1e-4 / bump)
