"""Day-count conventions (ISDA 2006 definitions / ICMA)."""
from __future__ import annotations
from datetime import date
from enum import Enum
import calendar


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    THIRTY_360_US = "30/360 US"      # Bond basis
    THIRTY_E_360 = "30E/360"         # Eurobond basis


def _is_leap(y: int) -> bool:
    return calendar.isleap(y)


def _last_day_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def _thirty_360_days(d1: date, d2: date, convention: DayCount) -> int:
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if convention == DayCount.THIRTY_E_360:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    else:  # 30/360 US
        if _last_day_feb(d1) and _last_day_feb(d2):
            dd2 = 30
        if _last_day_feb(d1):
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def day_count_days(d1: date, d2: date, dc: DayCount) -> int:
    """Number of days between d1 and d2 under the convention's counting rule."""
    if dc in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360):
        return _thirty_360_days(d1, d2, dc)
    return (d2 - d1).days


def year_fraction(d1: date, d2: date, dc: DayCount) -> float:
    """Year fraction from d1 to d2. Antisymmetric: yf(a,b) = -yf(b,a)."""
    if d1 == d2:
        return 0.0
    if d2 < d1:
        return -year_fraction(d2, d1, dc)
    if dc == DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if dc == DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if dc == DayCount.ACT_ACT_ISDA:
        if d1.year == d2.year:
            return (d2 - d1).days / (366.0 if _is_leap(d1.year) else 365.0)
        end_y1 = date(d1.year + 1, 1, 1)
        start_y2 = date(d2.year, 1, 1)
        first = (end_y1 - d1).days / (366.0 if _is_leap(d1.year) else 365.0)
        last = (d2 - start_y2).days / (366.0 if _is_leap(d2.year) else 365.0)
        return first + (d2.year - d1.year - 1) + last
    return _thirty_360_days(d1, d2, dc) / 360.0
