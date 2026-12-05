"""Coupon schedule generation.

Schedules are rolled **backward from maturity** on a fixed grid
``grid(j) = maturity - j * (12 / frequency) months`` (always offset from the maturity
anchor, never chained, so month-end clamping cannot drift). Any irregularity therefore
lands in the *first* period (short or long front stub), which is market standard.

Accrual dates are unadjusted; payment dates are business-day adjusted. Street-convention
yield maths uses the unadjusted grid, cash-flow-date conventions (XIRR, curves) use the
adjusted payment dates.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, timedelta

from .bond import Bond
from .calendar import HolidayCalendar
from .dates import add_months
from .daycount import thirty_days, year_fraction
from .errors import ScheduleError

_MAX_PERIODS = 1300  # 100y monthly + slack


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon: float  # per 100 face
    grid_index: int  # accrual_end == grid_date(bond, grid_index)
    is_stub: bool


@dataclass(frozen=True, slots=True)
class Schedule:
    bond: Bond
    periods: tuple[CouponPeriod, ...]
    accrual_ends: tuple[date, ...]

    def period_index(self, settle: date) -> int:
        """Index of the period with ``accrual_start <= settle < accrual_end``."""
        return bisect_right(self.accrual_ends, settle)


def grid_date(bond: Bond, j: int) -> date:
    return add_months(bond.maturity_date, -j * bond.months_per_period, bond.eom)


def period_units(bond: Bond, start: date, end: date, j_end: int) -> float:
    """Length of ``[start, end]`` measured in regular coupon periods.

    ``grid_date(bond, j_end)`` must be the first grid date on or after ``end``.
    30/360-family bonds measure in 30/360 days; all actual-day conventions use the
    ICMA notional-period method: sum over notional periods of overlap / period length.
    This one function gives the accrued fraction, the street-yield exponent for
    the first cash flow, and ICMA stub coupons (short *or* long) consistently.
    """
    if end < start:
        raise ValueError("period_units requires start <= end")
    if end == start:
        return 0.0
    dc = bond.day_count
    if dc.is_thirty:
        return thirty_days(dc, start, end, bond.eom) * bond.frequency / 360.0
    total = 0.0
    j = j_end
    for _ in range(_MAX_PERIODS):
        hi = grid_date(bond, j)
        lo = grid_date(bond, j + 1)
        ov_lo = start if start > lo else lo
        ov_hi = end if end < hi else hi
        if ov_hi > ov_lo:
            total += (ov_hi - ov_lo).days / (hi - lo).days
        if lo <= start:
            return total
        j += 1
    raise ScheduleError("period_units exceeded maximum period count")


def _coupon_amount(bond: Bond, start: date, end: date, j: int, is_stub: bool) -> float:
    c, f, dc = bond.coupon_pct, bond.frequency, bond.day_count
    if dc.fixed_coupon:
        if not is_stub:
            return c / f
        if dc.is_thirty:
            return c * thirty_days(dc, start, end, bond.eom) / 360.0
        return c / f * period_units(bond, start, end, j)
    return c * year_fraction(dc, start, end)


def _months_between(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + (b.month - a.month)


def _last_index_after(bond: Bond, d: date) -> int:
    """Largest grid index j with ``grid_date(bond, j) > d`` (requires d < maturity).

    O(1): estimate from the month difference, then correct by at most a step or two.
    """
    j = max(_months_between(d, bond.maturity_date) // bond.months_per_period, 0)
    while j > 0 and grid_date(bond, j) <= d:
        j -= 1
    while grid_date(bond, j + 1) > d:
        j += 1
        if j > _MAX_PERIODS:
            raise ScheduleError("schedule exceeds maximum period count")
    return j


def _first_index(bond: Bond) -> int:
    """Grid index of the first coupon date."""
    fcd = bond.first_coupon_date
    if fcd is None:
        return _last_index_after(bond, bond.issue_date)
    j = _last_index_after(bond, fcd - timedelta(days=1))  # largest j with grid(j) >= fcd
    if grid_date(bond, j) != fcd:
        raise ScheduleError(
            f"first_coupon_date {fcd} is not on the regular schedule rolled back "
            f"from maturity {bond.maturity_date} (eom={bond.eom})"
        )
    return j


def periods_from(bond: Bond, cal: HolidayCalendar, settle: date) -> tuple[CouponPeriod, ...]:
    """Coupon periods with ``accrual_end > settle``, current period first.

    Generation is *lazy*: cost is proportional to the remaining periods only, not the
    bond's full history (a 30y monthly bond issued 20y ago needs 120 periods, not 360).
    No memoisation is needed, so memory stays flat however many instruments are priced.
    """
    if bond.frequency == 0:
        pay = cal.adjust(bond.maturity_date, bond.bdc)
        return (CouponPeriod(bond.issue_date, bond.maturity_date, pay, 0.0, 0, False),)
    j_first = _first_index(bond)
    j_cur = min(_last_index_after(bond, settle), j_first)
    grid = [grid_date(bond, j) for j in range(j_cur + 1, -1, -1)]  # ascending: grid(j_cur+1) .. maturity
    out = []
    for pos, j in enumerate(range(j_cur, -1, -1)):
        end = grid[pos + 1]
        if j == j_first:
            start = bond.issue_date
            is_stub = start != grid_date(bond, j + 1)
        else:
            start, is_stub = grid[pos], False
        out.append(CouponPeriod(start, end, cal.adjust(end, bond.bdc),
                                _coupon_amount(bond, start, end, j, is_stub), j, is_stub))
    return tuple(out)


def build_schedule(bond: Bond, cal: HolidayCalendar) -> Schedule:
    """The bond's complete coupon schedule, from issue to maturity."""
    periods = periods_from(bond, cal, bond.issue_date)
    return Schedule(bond, periods, tuple(p.accrual_end for p in periods))
