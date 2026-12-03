"""Coupon schedule generation, business-day adjustment, end-of-month rules."""
from __future__ import annotations
from datetime import date, timedelta
from enum import Enum, IntEnum
from typing import List
import calendar


class Frequency(IntEnum):
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class BusinessDayConvention(str, Enum):
    NONE = "none"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Add months; clamp to month end. If eom, a month-end anchor stays month-end."""
    total = d.year * 12 + (d.month - 1) + months
    y, m = divmod(total, 12)
    m += 1
    last = calendar.monthrange(y, m)[1]
    if eom and d.day == calendar.monthrange(d.year, d.month)[1]:
        return date(y, m, last)
    return date(y, m, min(d.day, last))


def is_business_day(d: date, holidays: frozenset = frozenset()) -> bool:
    return d.weekday() < 5 and d not in holidays


def adjust(d: date, bdc: BusinessDayConvention, holidays: frozenset = frozenset()) -> date:
    if bdc == BusinessDayConvention.NONE or is_business_day(d, holidays):
        return d
    if bdc == BusinessDayConvention.PRECEDING:
        while not is_business_day(d, holidays):
            d -= timedelta(days=1)
        return d
    orig = d
    while not is_business_day(d, holidays):
        d += timedelta(days=1)
    if bdc == BusinessDayConvention.MODIFIED_FOLLOWING and d.month != orig.month:
        d = orig
        while not is_business_day(d, holidays):
            d -= timedelta(days=1)
    return d


def generate_schedule(maturity: date, frequency: int, issue: date,
                      eom: bool = False) -> List[date]:
    """Unadjusted coupon dates rolled BACKWARD from maturity, strictly after issue.

    Returns ascending list [first_coupon (maybe a short stub end), ..., maturity].
    """
    if maturity <= issue:
        raise ValueError("maturity must be after issue date")
    step = 12 // int(frequency)
    dates = [maturity]
    n = 1
    while True:
        d = add_months(maturity, -step * n, eom)
        if d <= issue:
            break
        dates.append(d)
        n += 1
    return sorted(dates)


def previous_coupon_date(first: date, frequency: int, eom: bool = False) -> date:
    """Notional coupon date one period before `first` (start of first period)."""
    return add_months(first, -(12 // int(frequency)), eom)
