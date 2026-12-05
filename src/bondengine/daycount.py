"""Day-count conventions.

Implemented exactly as specified in the ISDA 2006 definitions (section 4.16) and the
SIA "30/360 US" end-of-month rules. Every function works on integer day counts first
and divides once at the end, so results are exactly representable whenever the
mathematical value is (e.g. 30/360 of a regular semi-annual period is exactly 0.5).
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from .dates import is_leap, is_month_end
from .errors import TermSheetError


class DayCount(str, Enum):
    THIRTY_360 = "30/360"  # 30/360 US (SIA / bond basis, with Feb month-end rule)
    THIRTY_E_360 = "30E/360"  # Eurobond basis
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"

    @classmethod
    def parse(cls, text: str) -> "DayCount":
        key = text.strip().upper().replace(" ", "")
        try:
            return _ALIASES[key]
        except KeyError:
            raise TermSheetError(
                f"unsupported day count {text!r}; expected one of {sorted(_ALIASES)}"
            ) from None

    @property
    def is_thirty(self) -> bool:
        return self in (DayCount.THIRTY_360, DayCount.THIRTY_E_360)

    @property
    def fixed_coupon(self) -> bool:
        """True if a *regular* period always pays exactly ``rate / frequency``.

        This holds for 30/360-family and ACT/ACT-ICMA bonds. For ACT/360, ACT/365F and
        ACT/ACT-ISDA the coupon is ``rate * year_fraction`` and varies period to period.
        """
        return self in (DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.ACT_ACT_ICMA)


_ALIASES: dict[str, DayCount] = {
    "30/360": DayCount.THIRTY_360,
    "30/360US": DayCount.THIRTY_360,
    "30U/360": DayCount.THIRTY_360,
    "BONDBASIS": DayCount.THIRTY_360,
    "30E/360": DayCount.THIRTY_E_360,
    "EUROBOND": DayCount.THIRTY_E_360,
    "ACT/360": DayCount.ACT_360,
    "A/360": DayCount.ACT_360,
    "ACT/365F": DayCount.ACT_365F,
    "ACT/365": DayCount.ACT_365F,
    "ACT/365FIXED": DayCount.ACT_365F,
    "A/365F": DayCount.ACT_365F,
    "ACT/ACT-ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACTISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT-ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACTICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT": DayCount.ACT_ACT_ICMA,
}


def _is_feb_end(d: date) -> bool:
    return d.month == 2 and is_month_end(d)


def days_30_360_us(d1: date, d2: date, eom: bool) -> int:
    """30/360 US (SIA) day count. The February rules apply only to EOM bonds."""
    dd1, dd2 = d1.day, d2.day
    if eom and _is_feb_end(d1) and _is_feb_end(d2):
        dd2 = 30
    if eom and _is_feb_end(d1):
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def days_30e_360(d1: date, d2: date) -> int:
    dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def thirty_days(dc: DayCount, d1: date, d2: date, eom: bool) -> int:
    if dc is DayCount.THIRTY_360:
        return days_30_360_us(d1, d2, eom)
    if dc is DayCount.THIRTY_E_360:
        return days_30e_360(d1, d2)
    raise ValueError(f"{dc} is not a 30/360-family convention")


def _act_act_isda(d1: date, d2: date) -> float:
    if d1 == d2:
        return 0.0
    total = 0.0
    cur = d1
    while cur.year < d2.year:
        year_start = date(cur.year + 1, 1, 1)
        total += (year_start - cur).days / (366 if is_leap(cur.year) else 365)
        cur = year_start
    total += (d2 - cur).days / (366 if is_leap(d2.year) else 365)
    return total


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    *,
    eom: bool = False,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Year fraction between ``d1`` and ``d2`` (``d1 <= d2``).

    ACT/ACT-ICMA needs the enclosing regular reference period and the coupon
    frequency; it is only defined for ``ref_start <= d1 <= d2 <= ref_end``.
    Multi-period (stub) ICMA fractions are handled by the schedule module.
    """
    if d2 < d1:
        raise ValueError(f"year_fraction requires d1 <= d2, got {d1} > {d2}")
    if dc.is_thirty:
        return thirty_days(dc, d1, d2, eom) / 360.0
    if dc is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if dc is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    # ACT/ACT-ICMA
    if ref_start is None or ref_end is None or not frequency:
        raise ValueError("ACT/ACT-ICMA requires ref_start, ref_end and frequency")
    if not (ref_start <= d1 <= d2 <= ref_end):
        raise ValueError("ACT/ACT-ICMA dates must lie inside the reference period")
    return (d2 - d1).days / ((ref_end - ref_start).days * frequency)
