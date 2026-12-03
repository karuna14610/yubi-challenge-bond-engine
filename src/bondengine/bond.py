"""Term-sheet model: schedule, cash flows, accrued interest."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from bisect import bisect_right
from functools import lru_cache
from typing import List, Tuple

from .daycount import DayCount, day_count_days
from .schedule import (BusinessDayConvention, adjust, generate_schedule,
                       previous_coupon_date)


@dataclass(frozen=True)
class Bond:
    """Fixed-rate bullet bond term sheet (all fields hashable => cacheable)."""
    bond_id: str
    coupon_rate: float                 # annual, decimal (0.0725 = 7.25%)
    frequency: int                     # coupons per year: 1, 2, 4, 12
    issue_date: date
    maturity_date: date
    day_count: DayCount = DayCount.THIRTY_360_US
    bdc: BusinessDayConvention = BusinessDayConvention.NONE
    eom: bool = False
    face: float = 100.0
    redemption: float = 100.0          # % of par paid at maturity
    holidays: frozenset = field(default_factory=frozenset)

    def __post_init__(self):
        if self.frequency not in (1, 2, 4, 12):
            raise ValueError(f"unsupported frequency {self.frequency}")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity must be after issue")
        if self.coupon_rate < 0 or self.face <= 0 or self.redemption < 0:
            raise ValueError("coupon_rate/redemption must be >= 0 and face > 0")

    # ---- schedule -------------------------------------------------------
    def coupon_dates(self) -> List[date]:
        """Unadjusted coupon (accrual) dates, ascending, ending at maturity."""
        return list(_schedule(self))

    def payment_date(self, d: date) -> date:
        return adjust(d, self.bdc, self.holidays)

    def regular_coupon(self) -> float:
        return self.face * self.coupon_rate / self.frequency

    def _bracket(self, settle: date) -> Tuple[date, date, int]:
        """(prev_coupon, next_coupon, index of next coupon) around settle."""
        dates = _schedule(self)
        if settle >= dates[-1]:
            raise ValueError("settlement on/after maturity: nothing to price")
        if settle < self.issue_date:
            raise ValueError("settlement before issue date")
        idx = bisect_right(dates, settle)
        prev = dates[idx - 1] if idx > 0 else previous_coupon_date(dates[0], self.frequency, self.eom)
        return prev, dates[idx], idx

    # ---- cash flows & accrual --------------------------------------------
    def accrued_interest(self, settle: date) -> float:
        prev, nxt, _ = self._bracket(settle)
        start = max(prev, self.issue_date)
        period = day_count_days(prev, nxt, self.day_count)
        return self.regular_coupon() * day_count_days(start, settle, self.day_count) / period

    def cashflows(self, settle: date) -> List[Tuple[date, float]]:
        """Future (unadjusted accrual date, amount); last amount includes redemption."""
        dates = _schedule(self)
        prev, nxt, idx = self._bracket(settle)
        out = []
        c = self.regular_coupon()
        for i in range(idx, len(dates)):
            amt = c
            if i == 0:  # short first period: pro-rata by day count
                p0 = previous_coupon_date(dates[0], self.frequency, self.eom)
                full = day_count_days(p0, dates[0], self.day_count)
                part = day_count_days(max(p0, self.issue_date), dates[0], self.day_count)
                amt = c * part / full
            out.append((dates[i], amt))
        last_d, last_a = out[-1]
        out[-1] = (last_d, last_a + self.face * self.redemption / 100.0)
        return out

    def pricing_inputs(self, settle: date) -> Tuple[float, List[float], float]:
        """(w, amounts, accrued): w = fraction of current period remaining."""
        dates = _schedule(self)
        prev, nxt, idx = self._bracket(settle)
        dc = self.day_count
        period = day_count_days(prev, nxt, dc)
        w = day_count_days(settle, nxt, dc) / period
        c = self.regular_coupon()
        accrued = c * day_count_days(max(prev, self.issue_date), settle, dc) / period
        amounts = [c] * (len(dates) - idx)
        if idx == 0:  # short first period: pro-rata by day count
            full = period
            part = day_count_days(max(prev, self.issue_date), nxt, dc)
            amounts[0] = c * part / full
        amounts[-1] += self.face * self.redemption / 100.0
        return w, amounts, accrued


@lru_cache(maxsize=65536)
def _schedule(bond: Bond) -> Tuple[date, ...]:
    return tuple(generate_schedule(bond.maturity_date, bond.frequency,
                                   bond.issue_date, bond.eom))
