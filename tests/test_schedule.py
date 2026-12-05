"""Coupon schedules: regular, short/long front stubs, end-of-month, business days."""

from datetime import date

import pytest

from bondengine.calendar import BusinessDayConvention as BDC
from bondengine.calendar import HolidayCalendar
from bondengine.dates import add_months, is_month_end
from bondengine.daycount import DayCount
from bondengine.errors import ScheduleError, TermSheetError
from bondengine.schedule import build_schedule
from conftest import CAL, make_bond


def test_regular_semiannual():
    s = build_schedule(make_bond(day_count=DayCount.THIRTY_360), CAL)
    assert len(s.periods) == 20
    assert not any(p.is_stub for p in s.periods)
    assert all(p.coupon == 3.5 for p in s.periods)
    assert s.periods[0].accrual_start == date(2020, 1, 15)
    assert s.periods[-1].accrual_end == date(2030, 1, 15)
    # contiguity invariant: every period starts where the previous ended
    assert all(a.accrual_end == b.accrual_start for a, b in zip(s.periods, s.periods[1:]))


def test_short_front_stub_icma_coupon():
    b = make_bond(issue_date=date(2020, 3, 1), maturity_date=date(2025, 1, 15))
    first = build_schedule(b, CAL).periods[0]
    assert first.is_stub and first.accrual_end == date(2020, 7, 15)
    assert first.coupon == pytest.approx(3.5 * 136 / 182, abs=1e-14)


def test_long_first_coupon_via_first_coupon_date():
    b = make_bond(issue_date=date(2020, 1, 1), first_coupon_date=date(2020, 12, 15), maturity_date=date(2025, 6, 15))
    first = build_schedule(b, CAL).periods[0]
    assert first.is_stub and first.accrual_end == date(2020, 12, 15)
    assert first.coupon == pytest.approx(3.5 * (1 + 166 / 183), abs=1e-14)


def test_first_coupon_date_off_grid_rejected():
    b = make_bond(issue_date=date(2020, 1, 1), first_coupon_date=date(2020, 12, 10), maturity_date=date(2025, 6, 15))
    with pytest.raises(ScheduleError):
        build_schedule(b, CAL)


def test_eom_rolls_to_month_end():
    b = make_bond(issue_date=date(2020, 6, 30), maturity_date=date(2030, 6, 30))
    assert b.eom is True
    assert all(is_month_end(p.accrual_end) for p in build_schedule(b, CAL).periods)


def test_non_eom_rolls_from_anchor_without_drift():
    b = make_bond(issue_date=date(2020, 8, 31), maturity_date=date(2030, 8, 31), eom=False)
    ends = [p.accrual_end for p in build_schedule(b, CAL).periods]
    assert date(2029, 8, 31) in ends and date(2029, 2, 28) in ends and date(2028, 2, 29) in ends
    assert add_months(date(2030, 8, 31), -6) == date(2030, 2, 28)


def test_business_day_adjustment():
    hol = HolidayCalendar("X", frozenset({date(2026, 1, 26)}))
    sat = date(2026, 1, 31)
    assert hol.adjust(sat, BDC.FOLLOWING) == date(2026, 2, 2)
    assert hol.adjust(sat, BDC.MODIFIED_FOLLOWING) == date(2026, 1, 30)
    assert hol.adjust(sat, BDC.PRECEDING) == date(2026, 1, 30)
    assert hol.adjust(sat, BDC.UNADJUSTED) == sat
    assert hol.adjust(date(2026, 1, 25), BDC.FOLLOWING) == date(2026, 1, 27)  # Sun + Mon holiday


def test_payment_dates_adjusted_but_accrual_unadjusted():
    b = make_bond(issue_date=date(2016, 1, 31), maturity_date=date(2026, 1, 31))
    last = build_schedule(b, CAL).periods[-1]
    assert last.accrual_end == date(2026, 1, 31) and last.payment_date == date(2026, 2, 2)


def test_zero_coupon_single_period():
    b = make_bond(coupon_rate=0.0, frequency=0, day_count=DayCount.ACT_365F)
    s = build_schedule(b, CAL)
    assert len(s.periods) == 1 and s.periods[0].coupon == 0.0


@pytest.mark.parametrize("kw", [
    dict(maturity_date=date(2019, 1, 1)),
    dict(frequency=3),
    dict(coupon_rate=-0.01),
    dict(coupon_rate=float("nan")),
    dict(frequency=0, coupon_rate=0.05),
    dict(redemption=0.0),
    dict(first_coupon_date=date(2035, 1, 1)),
    dict(maturity_date=date(2125, 1, 15)),
])
def test_invalid_term_sheets_rejected(kw):
    with pytest.raises(TermSheetError):
        make_bond(**kw)
