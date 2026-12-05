"""Input/output: market data JSON, term-sheet CSV rows, result CSV.

Input schema (bonds CSV, one row per instrument; header names are case-insensitive)

  required : bond_id, issue_date, maturity_date, coupon_rate (percent, e.g. 7.25),
             frequency (0/1/2/4/12), day_count
  optional : bdc, calendar, eom (true/false), redemption (per 100), first_coupon_date,
             yield_convention (STREET|XIRR), settlement_date, curve,
             quote_type (CLEAN_PRICE|DIRTY_PRICE|YIELD|SPREAD_BP|NONE), quote_value
             YIELD is in percent, SPREAD_BP in basis points over ``curve``,
             NONE prices at fair value on ``curve``.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path

from .bond import Bond
from .calendar import BusinessDayConvention, CalendarRegistry, HolidayCalendar
from .cashflows import YieldConvention
from .curve import ZeroCurve
from .dates import parse_date
from .daycount import DayCount
from .errors import MarketDataError, QuoteError, TermSheetError


class QuoteType(str, Enum):
    CLEAN_PRICE = "CLEAN_PRICE"
    DIRTY_PRICE = "DIRTY_PRICE"
    YIELD = "YIELD"
    SPREAD_BP = "SPREAD_BP"
    NONE = "NONE"


@dataclass(frozen=True)
class MarketData:
    settlement_date: date
    curves: Mapping[str, ZeroCurve]
    calendars: CalendarRegistry

    def curve(self, name: str) -> ZeroCurve:
        try:
            return self.curves[name.strip().upper()]
        except KeyError:
            raise MarketDataError(f"unknown curve {name!r}; known: {sorted(self.curves)}") from None


@dataclass(frozen=True)
class Instrument:
    bond: Bond
    settle: date
    convention: YieldConvention
    quote_type: QuoteType
    quote_value: float | None
    curve: str | None


# ---------------------------------------------------------------------- market data
def load_market(path: str | Path) -> MarketData:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return market_from_dict(raw)


def market_from_dict(raw: Mapping) -> MarketData:
    try:
        settle = parse_date(raw["settlement_date"])
        curves = {
            name.upper(): ZeroCurve.from_lists(name.upper(), spec["tenors"], spec["zero_rates"])
            for name, spec in raw.get("curves", {}).items()
        }
        cals = [
            HolidayCalendar(name.upper(), frozenset(parse_date(d) for d in days))
            for name, days in raw.get("calendars", {}).items()
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise MarketDataError(f"malformed market data: {exc}") from exc
    return MarketData(settle, curves, CalendarRegistry(cals))


# ---------------------------------------------------------------------- bonds CSV
def read_rows(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        return [{(k or "").strip().lower(): (v or "").strip() for k, v in row.items()} for row in reader]


def _req(row: Mapping[str, str], key: str) -> str:
    value = row.get(key, "")
    if value == "":
        raise TermSheetError(f"missing required field {key!r}")
    return value


def _float(text: str, field: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise TermSheetError(f"field {field!r}: {text!r} is not a number") from None
    if not math.isfinite(value):
        raise TermSheetError(f"field {field!r} must be finite")
    return value


def _date(text: str, field: str) -> date:
    try:
        return parse_date(text)
    except ValueError:
        raise TermSheetError(f"field {field!r}: {text!r} is not a YYYY-MM-DD date") from None


def _bool(text: str) -> bool | None:
    t = text.strip().lower()
    if t == "":
        return None
    if t in ("true", "1", "yes", "y"):
        return True
    if t in ("false", "0", "no", "n"):
        return False
    raise TermSheetError(f"cannot parse boolean {text!r}")


def parse_bond(row: Mapping[str, str]) -> Bond:
    freq_text = _req(row, "frequency")
    try:
        frequency = int(freq_text)
    except ValueError:
        raise TermSheetError(f"frequency {freq_text!r} is not an integer") from None
    fcd = row.get("first_coupon_date", "")
    return Bond(
        bond_id=_req(row, "bond_id"),
        issue_date=_date(_req(row, "issue_date"), "issue_date"),
        maturity_date=_date(_req(row, "maturity_date"), "maturity_date"),
        coupon_rate=_float(_req(row, "coupon_rate"), "coupon_rate") / 100.0,
        frequency=frequency,
        day_count=DayCount.parse(_req(row, "day_count")),
        bdc=BusinessDayConvention.parse(row.get("bdc") or "FOLLOWING"),
        calendar=(row.get("calendar") or "WEEKENDS").upper(),
        eom=_bool(row.get("eom", "")),
        redemption=_float(row.get("redemption") or "100", "redemption"),
        first_coupon_date=_date(fcd, "first_coupon_date") if fcd else None,
    )


def parse_instrument(row: Mapping[str, str], market: MarketData) -> Instrument:
    bond = parse_bond(row)
    settle_text = row.get("settlement_date", "")
    settle = _date(settle_text, "settlement_date") if settle_text else market.settlement_date
    convention = YieldConvention.parse(row.get("yield_convention") or "STREET")

    qt_text = (row.get("quote_type") or "NONE").strip().upper()
    try:
        quote_type = QuoteType(qt_text)
    except ValueError:
        raise QuoteError(f"unsupported quote_type {qt_text!r}") from None
    quote_value = None
    if quote_type is not QuoteType.NONE:
        quote_value = _float(_req(row, "quote_value"), "quote_value")
    curve = row.get("curve") or None
    if quote_type in (QuoteType.SPREAD_BP, QuoteType.NONE) and curve is None:
        raise QuoteError(f"quote_type {quote_type.value} requires a curve")
    return Instrument(bond, settle, convention, quote_type, quote_value, curve)


# ---------------------------------------------------------------------- results CSV
RESULT_COLUMNS = (
    "bond_id", "status", "error", "settlement_date", "next_coupon_date", "n_cashflows",
    "clean_price", "dirty_price", "accrued", "ytm_pct", "macaulay_duration", "modified_duration",
    "convexity", "dv01", "yield_elasticity", "curve_fair_clean", "z_spread_bp",
)


def write_results(path: str | Path, results: Iterable[Mapping[str, object]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in RESULT_COLUMNS})
