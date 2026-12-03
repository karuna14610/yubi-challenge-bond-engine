from datetime import date
import pytest
from bondengine import DayCount, year_fraction, day_count_days, generate_schedule
from bondengine.schedule import adjust, add_months, BusinessDayConvention as B


def test_isda_act_act_reference_example():
    # ISDA 2006 sample: 1-Nov-2003 -> 1-May-2004 = 61/365 + 121/366
    assert year_fraction(date(2003, 11, 1), date(2004, 5, 1), DayCount.ACT_ACT_ISDA) == pytest.approx(0.497724, abs=1e-6)


def test_thirty_360_us_vs_eurobond_edge_cases():
    assert day_count_days(date(2007, 1, 31), date(2007, 2, 28), DayCount.THIRTY_360_US) == 28
    assert day_count_days(date(2008, 2, 29), date(2008, 3, 31), DayCount.THIRTY_360_US) == 30
    assert day_count_days(date(2008, 2, 29), date(2008, 3, 31), DayCount.THIRTY_E_360) == 31
    assert day_count_days(date(2007, 2, 28), date(2007, 3, 31), DayCount.THIRTY_360_US) == 30  # both Feb-end rule


@pytest.mark.parametrize("dc", list(DayCount))
def test_antisymmetry_and_additivity(dc):
    a, b, c = date(2019, 3, 31), date(2021, 2, 28), date(2024, 2, 29)
    assert year_fraction(a, b, dc) == -year_fraction(b, a, dc)
    assert year_fraction(a, a, dc) == 0.0
    if dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        assert year_fraction(a, c, dc) == pytest.approx(year_fraction(a, b, dc) + year_fraction(b, c, dc), abs=1e-12)


def test_backward_roll_and_stub():
    s = generate_schedule(date(2030, 1, 15), 2, date(2020, 3, 1))
    assert s[0] == date(2020, 7, 15) and s[-1] == date(2030, 1, 15)
    assert all(b > a for a, b in zip(s, s[1:]))
    assert len(s) == 20


def test_eom_rule_and_leap_year():
    assert add_months(date(2024, 2, 29), 12, eom=True) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), 12, eom=True) == date(2026, 2, 28)
    assert add_months(date(2025, 2, 28), 12, eom=False) == date(2026, 2, 28)
    assert add_months(date(2025, 2, 28), 3, eom=True) == date(2025, 5, 31)
    assert add_months(date(2025, 2, 28), 3, eom=False) == date(2025, 5, 28)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)


def test_business_day_conventions():
    sat = date(2025, 5, 31)  # Saturday, month end
    assert adjust(sat, B.NONE) == sat
    assert adjust(sat, B.FOLLOWING) == date(2025, 6, 2)
    assert adjust(sat, B.MODIFIED_FOLLOWING) == date(2025, 5, 30)
    assert adjust(sat, B.PRECEDING) == date(2025, 5, 30)
    assert adjust(date(2025, 6, 2), B.FOLLOWING, frozenset({date(2025, 6, 2)})) == date(2025, 6, 3)


def test_schedule_rejects_bad_dates():
    with pytest.raises(ValueError):
        generate_schedule(date(2020, 1, 1), 2, date(2020, 1, 1))
