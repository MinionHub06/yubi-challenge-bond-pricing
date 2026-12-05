"""Term-sheet model. A :class:`Bond` is immutable and validated on construction."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction

from .calendar import BusinessDayConvention
from .dates import is_month_end
from .daycount import DayCount
from .errors import TermSheetError

SUPPORTED_FREQUENCIES = (0, 1, 2, 4, 12)  # 0 = zero-coupon
MAX_TENOR_YEARS = 100


@dataclass(frozen=True, slots=True)
class Bond:
    """A fixed-rate (or zero-coupon) bullet bond.

    All monetary amounts produced from a Bond are per 100 of face value.

    ``coupon_rate`` is a decimal (0.0725 == 7.25%). ``eom`` defaults to whether the
    maturity falls on a month end, which is the market-standard inference.
    """

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    frequency: int
    day_count: DayCount
    bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: str = "WEEKENDS"
    eom: bool | None = None
    redemption: float = 100.0
    first_coupon_date: date | None = None
    coupon_pct: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.bond_id:
            raise TermSheetError("bond_id must be non-empty")
        if self.maturity_date <= self.issue_date:
            raise TermSheetError("maturity_date must be after issue_date")
        if (self.maturity_date - self.issue_date).days > MAX_TENOR_YEARS * 366:
            raise TermSheetError(f"tenor exceeds {MAX_TENOR_YEARS} years")
        if self.frequency not in SUPPORTED_FREQUENCIES:
            raise TermSheetError(f"frequency must be one of {SUPPORTED_FREQUENCIES}")
        if not math.isfinite(self.coupon_rate) or not 0.0 <= self.coupon_rate <= 1.0:
            raise TermSheetError("coupon_rate must be a decimal in [0, 1]")
        if self.frequency == 0 and self.coupon_rate != 0.0:
            raise TermSheetError("zero-coupon bonds (frequency 0) must have coupon_rate 0")
        if not math.isfinite(self.redemption) or self.redemption <= 0:
            raise TermSheetError("redemption must be positive")
        if self.first_coupon_date is not None:
            if self.frequency == 0:
                raise TermSheetError("zero-coupon bonds cannot have a first_coupon_date")
            if not self.issue_date < self.first_coupon_date <= self.maturity_date:
                raise TermSheetError("first_coupon_date must be in (issue_date, maturity_date]")
        # The end-of-month rule is only *applicable* when the roll anchor (maturity) is a
        # month end (ISDA). eom=True on a mid-month maturity would otherwise roll the final
        # coupon away from maturity itself (found by the property-based schedule test).
        eom = is_month_end(self.maturity_date) if self.eom is None else (self.eom and is_month_end(self.maturity_date))
        object.__setattr__(self, "eom", eom)
        # Coupon per 100 face, reconstructed as an exact rational before scaling: in binary
        # floating point 0.07 * 100 == 7.000000000000001, which would make every coupon
        # amount (and therefore every price) off by an ulp. Term sheets quote coupons to at
        # most a few decimals, so limit_denominator(10**9) recovers the intended decimal.
        object.__setattr__(self, "coupon_pct", float(Fraction(self.coupon_rate).limit_denominator(10**9) * 100))

    @property
    def months_per_period(self) -> int:
        return 12 // self.frequency if self.frequency else 0
