"""Holiday calendars and business-day adjustment."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum

from .errors import MarketDataError, TermSheetError


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"

    @classmethod
    def parse(cls, text: str) -> "BusinessDayConvention":
        key = text.strip().upper().replace(" ", "_").replace("-", "_")
        key = {"MF": "MODIFIED_FOLLOWING", "MODFOLLOWING": "MODIFIED_FOLLOWING", "F": "FOLLOWING",
               "P": "PRECEDING", "NONE": "UNADJUSTED"}.get(key, key)
        try:
            return cls(key)
        except ValueError:
            raise TermSheetError(f"unsupported business-day convention {text!r}") from None


@dataclass(frozen=True)
class HolidayCalendar:
    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({5, 6})  # Saturday, Sunday

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        rolled = self._roll(d, +1)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING and rolled.month != d.month:
            return self._roll(d, -1)
        return rolled

    def _roll(self, d: date, step: int) -> date:
        one = timedelta(days=step)
        for _ in range(366):  # bounded: a calendar with a year of holidays is malformed
            d += one
            if self.is_business_day(d):
                return d
        raise MarketDataError(f"calendar {self.name!r} has no business day within a year of {d}")


WEEKENDS_ONLY = HolidayCalendar("WEEKENDS")


class CalendarRegistry:
    """Name -> calendar lookup; unknown names fail loudly instead of silently ignoring holidays."""

    def __init__(self, calendars: Iterable[HolidayCalendar] = ()) -> None:
        self._by_name: dict[str, HolidayCalendar] = {WEEKENDS_ONLY.name: WEEKENDS_ONLY}
        for cal in calendars:
            self._by_name[cal.name.upper()] = cal

    def get(self, name: str) -> HolidayCalendar:
        try:
            return self._by_name[name.strip().upper()]
        except KeyError:
            raise MarketDataError(f"unknown calendar {name!r}; known: {sorted(self._by_name)}") from None
