"""Projection of a bond's remaining cash flows as seen from a settlement date.

The output, :class:`CashflowSet`, is the *only* thing the pricing kernels see. It
reduces every convention to the generic form

    dirty(y) = sum_i  a_i * (1 + y / k) ** (-t_i)

so the scalar kernel, the vectorised batch kernel and the Decimal test oracle all
share one mathematical definition.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum

from .bond import Bond
from .calendar import HolidayCalendar
from .daycount import DayCount, thirty_days, year_fraction
from .errors import SettlementError, TermSheetError
from .schedule import CouponPeriod, period_units, periods_from


class YieldConvention(str, Enum):
    STREET = "STREET"  # periodic compounding at coupon frequency, fractional first period
    XIRR = "XIRR"  # annual effective, ACT/365 on actual payment dates (SEBI convention, India)

    @classmethod
    def parse(cls, text: str) -> "YieldConvention":
        key = text.strip().upper()
        try:
            return cls(key)
        except ValueError:
            raise TermSheetError(f"unsupported yield convention {text!r}") from None


@dataclass(frozen=True, slots=True)
class CashflowSet:
    amounts: tuple[float, ...]  # per 100 face, coupon + redemption on the final flow
    times: tuple[float, ...]  # discount exponents, in compounding periods
    k: float  # compounding periods per year
    years: tuple[float, ...]  # ACT/365F year fractions settle -> payment (for curve pricing)
    pay_dates: tuple[date, ...]
    accrued: float  # per 100 face
    settle: date
    next_coupon_date: date
    guess: float  # initial yield guess for solvers (the coupon rate)


def _accrued(bond: Bond, p: CouponPeriod, settle: date) -> float:
    if bond.frequency == 0:
        return 0.0
    if settle <= p.accrual_start:
        return 0.0
    dc = bond.day_count
    c = bond.coupon_pct
    if dc is DayCount.ACT_ACT_ICMA:
        acc = c / bond.frequency * period_units(bond, p.accrual_start, settle, p.grid_index)
    elif dc.is_thirty:
        acc = c * thirty_days(dc, p.accrual_start, settle, bond.eom) / 360.0
    else:
        acc = c * year_fraction(dc, p.accrual_start, settle)
    # Invariant: 0 <= accrued <= period coupon. 30/360 month-end quirks can push the raw
    # fraction a hair past the period length; market practice caps at the coupon.
    return min(max(acc, 0.0), p.coupon)


def project(
    bond: Bond,
    settle: date,
    cal: HolidayCalendar,
    convention: YieldConvention = YieldConvention.STREET,
) -> CashflowSet:
    if settle < bond.issue_date:
        raise SettlementError(f"settlement {settle} is before issue date {bond.issue_date}")
    if settle >= bond.maturity_date:
        raise SettlementError(f"bond matured on {bond.maturity_date} (settlement {settle})")

    future = periods_from(bond, cal, settle)
    n = len(future)

    amounts = [p.coupon for p in future]
    amounts[-1] += bond.redemption
    pay_dates = tuple(p.payment_date for p in future)
    # A payment can be rolled *before* settlement only under PRECEDING on a holiday
    # cluster; clamp at zero time rather than discount backwards.
    years = tuple(max((d - settle).days, 0) / 365.0 for d in pay_dates)

    if convention is YieldConvention.XIRR:
        k = 1.0
        times = years
    elif bond.frequency == 0:
        k = 1.0
        dc = DayCount.ACT_ACT_ISDA if bond.day_count is DayCount.ACT_ACT_ICMA else bond.day_count
        times = (year_fraction(dc, settle, bond.maturity_date, eom=bond.eom),)
    else:
        k = float(bond.frequency)
        first = future[0]
        t0 = period_units(bond, settle, first.accrual_end, first.grid_index)
        times = tuple(t0 + i for i in range(n))

    return CashflowSet(
        amounts=tuple(amounts),
        times=tuple(times),
        k=k,
        years=years,
        pay_dates=pay_dates,
        accrued=_accrued(bond, future[0], settle),
        settle=settle,
        next_coupon_date=future[0].accrual_end,
        guess=bond.coupon_rate if bond.coupon_rate > 0 else 0.05,
    )
