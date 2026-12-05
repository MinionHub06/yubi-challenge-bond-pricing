"""Calendar-arithmetic primitives (pure, allocation-free, no third-party deps)."""

from __future__ import annotations

import calendar as _cal
from datetime import date


_DIM = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def days_in_month(year: int, month: int) -> int:
    # Table lookup: calendar.monthrange also computes the weekday (and, on 3.12, builds an
    # IntEnum for it), which made it the single hottest call in schedule generation.
    if month == 2 and _cal.isleap(year):
        return 29
    return _DIM[month]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def is_leap(year: int) -> bool:
    return _cal.isleap(year)


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months.

    The day is clamped to the target month's length (Jan-31 + 1M -> Feb-28/29).
    With ``eom=True`` the result is always pinned to month end, which is the
    end-of-month rule used for bonds whose maturity falls on a month end.

    Callers that roll a schedule must always offset from the *same anchor*
    (``add_months(maturity, -k * step)``) rather than chaining calls, otherwise
    clamping drifts the day (31 -> 30 -> 28 ...).
    """
    m0 = d.month - 1 + months
    year = d.year + m0 // 12
    month = m0 % 12 + 1
    dim = days_in_month(year, month)
    if eom:
        return date(year, month, dim)
    return date(year, month, min(d.day, dim))


def parse_date(value: str) -> date:
    """Strict ISO-8601 (YYYY-MM-DD) parsing; raises ValueError otherwise."""
    value = value.strip()
    if len(value) != 10:
        raise ValueError(f"expected YYYY-MM-DD date, got {value!r}")
    return date.fromisoformat(value)
