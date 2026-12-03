"""Indian-market yield convention (XIRR) and yield-basis conversions.

Retail/secondary corporate-bond platforms in India quote yield as XIRR: the annual
effective rate r solving  dirty = SUM CF_i / (1+r)^(days_i/365)  using ACTUAL (business-day
adjusted) payment dates. This differs from the street/periodic yield used elsewhere.
"""
from __future__ import annotations
import math
from datetime import date

from .bond import Bond

R_LO, R_HI = -0.5, 10.0


def periodic_to_effective(y: float, f: int) -> float:
    return (1.0 + y / f) ** f - 1.0


def effective_to_periodic(e: float, f: int) -> float:
    return f * ((1.0 + e) ** (1.0 / f) - 1.0)


def periodic_to_continuous(y: float, f: int) -> float:
    return f * math.log1p(y / f)


def _flows(bond: Bond, settle: date):
    out = []
    for d, amt in bond.cashflows(settle):
        t = (bond.payment_date(d) - settle).days / 365.0
        if t < 0:
            raise ValueError("a cash flow is paid before settlement after business-day adjustment")
        out.append((t, amt))
    return out


def _pv(flows, r):
    return sum(a * (1.0 + r) ** -t for t, a in flows)


def price_from_xirr(bond: Bond, settle: date, xirr: float, clean: bool = True) -> float:
    pv = _pv(_flows(bond, settle), xirr)
    return pv - bond.accrued_interest(settle) if clean else pv


def xirr_yield(bond: Bond, settle: date, price: float, clean: bool = True, tol: float = 1e-13) -> float:
    flows = _flows(bond, settle)
    dirty = price + (bond.accrued_interest(settle) if clean else 0.0)
    if dirty <= 0:
        raise ValueError("price must be positive")
    lo, hi = R_LO, R_HI
    if not (_pv(flows, lo) >= dirty >= _pv(flows, hi)):
        raise ValueError("no XIRR in [-50%, 1000%] reproduces the given price")
    r = 0.5 * (lo + hi)
    for _ in range(200):
        p = _pv(flows, r)
        err = p - dirty
        if abs(err) <= tol * max(dirty, 1.0):
            return r
        if err > 0:
            lo = r
        else:
            hi = r
        slope = -sum(a * t * (1.0 + r) ** (-t - 1.0) for t, a in flows)
        step = r - err / slope if slope != 0 else float("nan")
        r = step if (math.isfinite(step) and lo < step < hi) else 0.5 * (lo + hi)
    raise ArithmeticError("XIRR did not converge")
