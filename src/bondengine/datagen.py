"""Seeded synthetic data: term sheets, market data and book-building bids.

Quotes are produced by pricing at a randomly drawn yield with the *scalar* reference
kernel, then rounding to market quote precision (4dp), so the sample is internally
consistent without being a lookup table: the engine still has to invert every quote.
A small fraction of deliberately malformed rows exercises the error path.
"""

from __future__ import annotations

import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path

from .bond import Bond
from .calendar import CalendarRegistry, HolidayCalendar
from .cashflows import YieldConvention, project
from .dates import add_months, days_in_month, parse_date
from .daycount import DayCount
from .errors import BondEngineError
from .pricing import dirty_price

BOND_COLUMNS = (
    "bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count", "bdc",
    "calendar", "eom", "redemption", "first_coupon_date", "yield_convention", "settlement_date",
    "curve", "quote_type", "quote_value",
)

DEFAULT_SETTLE = date(2026, 12, 8)

CURVES = {
    "INR-GSEC": {"tenors": [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40],
                 "zero_rates": [0.0640, 0.0648, 0.0655, 0.0662, 0.0668, 0.0679, 0.0688, 0.0697, 0.0705, 0.0710, 0.0714, 0.0716]},
    "USD-UST": {"tenors": [0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30],
                "zero_rates": [0.0430, 0.0425, 0.0410, 0.0395, 0.0390, 0.0392, 0.0400, 0.0412, 0.0440, 0.0445]},
}


def fixed_date_holidays(start_year: int = 2015, end_year: int = 2075) -> list[str]:
    """Indian fixed-date national holidays (Republic Day, Independence Day, Gandhi Jayanti)
    plus Christmas. Moveable festival holidays are deliberately omitted from the sample."""
    out = []
    for y in range(start_year, end_year + 1):
        out += [f"{y}-01-26", f"{y}-08-15", f"{y}-10-02", f"{y}-12-25"]
    return out


def market_dict(settle: date = DEFAULT_SETTLE) -> dict:
    return {"settlement_date": settle.isoformat(), "curves": CURVES, "calendars": {"IN": fixed_date_holidays()}}


def random_bond(rng: random.Random, bond_id: str, settle: date) -> Bond:
    freq = rng.choices([2, 1, 4, 12, 0], weights=[45, 25, 12, 8, 10])[0]
    if freq == 0:
        dc = rng.choice([DayCount.ACT_365F, DayCount.ACT_ACT_ISDA, DayCount.ACT_360])
    else:
        dc = rng.choice(list(DayCount))
    issue = settle - timedelta(days=rng.randint(1, 365 * 12))
    tenor_months = rng.choice([12, 24, 36, 60, 84, 120, 180, 240, 360])
    if freq == 12:
        tenor_months = min(tenor_months, 240)
    maturity = add_months(issue, tenor_months)
    while maturity <= settle:
        maturity = add_months(maturity, 60)
    if rng.random() < 0.15:  # month-end bonds exercise EOM rolling
        maturity = date(maturity.year, maturity.month, days_in_month(maturity.year, maturity.month))
    coupon = 0.0 if freq == 0 else round(rng.uniform(0.0, 0.12), 4)
    return Bond(bond_id, issue, maturity, coupon, freq, dc,
                calendar=rng.choice(["WEEKENDS", "IN"]))


def generate_bond_rows(n: int, seed: int, settle: date = DEFAULT_SETTLE, error_rate: float = 0.02) -> list[dict[str, str]]:
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    reg = CalendarRegistry([HolidayCalendar("IN", frozenset(parse_date(d) for d in fixed_date_holidays()))])
    while len(rows) < n:
        bid = f"B{len(rows) + 1:06d}"
        if rng.random() < error_rate:
            rows.append(_broken_row(rng, bid))
            continue
        bond = random_bond(rng, bid, settle)
        conv = YieldConvention.XIRR if rng.random() < 0.2 else YieldConvention.STREET
        try:
            cf = project(bond, settle, reg.get(bond.calendar), conv)
        except BondEngineError:
            continue
        curve = rng.choice(["INR-GSEC", "USD-UST", ""])
        qt = rng.choices(["CLEAN_PRICE", "DIRTY_PRICE", "YIELD", "SPREAD_BP", "NONE"], weights=[50, 10, 20, 10, 10])[0]
        if qt in ("SPREAD_BP", "NONE") and not curve:
            curve = "INR-GSEC"
        # Yield = rough sovereign level + credit spread, so Z-spreads come out realistic.
        y = {"USD-UST": 0.041}.get(curve, 0.069) + rng.uniform(-0.003, 0.045)
        dirty = dirty_price(cf, y)
        value = {
            "CLEAN_PRICE": f"{dirty - cf.accrued:.4f}",
            "DIRTY_PRICE": f"{dirty:.4f}",
            "YIELD": f"{y * 100:.4f}",
            "SPREAD_BP": f"{rng.uniform(-20, 450):.2f}",
            "NONE": "",
        }[qt]
        rows.append({
            "bond_id": bid, "issue_date": bond.issue_date.isoformat(), "maturity_date": bond.maturity_date.isoformat(),
            "coupon_rate": f"{bond.coupon_rate * 100:.4f}", "frequency": str(bond.frequency),
            "day_count": bond.day_count.value, "bdc": "FOLLOWING", "calendar": bond.calendar,
            "eom": "", "redemption": "100", "first_coupon_date": "", "yield_convention": conv.value,
            "settlement_date": "", "curve": curve, "quote_type": qt, "quote_value": value,
        })
    return rows


def _broken_row(rng: random.Random, bid: str) -> dict[str, str]:
    base = {"bond_id": bid, "issue_date": "2020-01-15", "maturity_date": "2030-01-15", "coupon_rate": "7.0",
            "frequency": "2", "day_count": "30/360", "quote_type": "CLEAN_PRICE", "quote_value": "99.5"}
    defect = rng.choice(["matured", "bad_dc", "neg_coupon", "bad_date", "absurd_price", "bad_freq", "no_curve"])
    if defect == "matured":
        base["maturity_date"] = "2024-01-15"
    elif defect == "bad_dc":
        base["day_count"] = "ACT/999"
    elif defect == "neg_coupon":
        base["coupon_rate"] = "-1.5"
    elif defect == "bad_date":
        base["issue_date"] = "2020-02-30"
    elif defect == "absurd_price":
        base["quote_value"] = "-5"
    elif defect == "bad_freq":
        base["frequency"] = "3"
    else:
        base["quote_type"] = "SPREAD_BP"
        base["quote_value"] = "100"
    return base


def generate_bids(seed: int, n: int = 60, centre: float = 0.0745) -> list[dict[str, str]]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        y = round(centre + rng.gauss(0, 0.0015), 4)  # bids in 1bp increments, clustered
        out.append({"bid_id": f"BID{i + 1:04d}", "investor": f"INV{rng.randint(1, 25):03d}",
                    "yield_pct": f"{y * 100:.2f}", "quantity": str(rng.choice([50, 100, 250, 500, 1000, 2500]))})
    return out


SAMPLE_ISSUE = {
    "bond_id": "NEWISSUE-2031", "issue_date": "2026-12-08", "maturity_date": "2031-12-08",
    "coupon_rate": "7.40", "frequency": "1", "day_count": "ACT/ACT-ISDA", "calendar": "IN",
    "yield_convention": "XIRR", "issue_size_units": 12000,
}


def write_sample_data(outdir: str | Path, n: int = 1000, seed: int = 20261206) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sample_bonds.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=BOND_COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in generate_bond_rows(n, seed):
            w.writerow({k: r.get(k, "") for k in BOND_COLUMNS})
    (out / "market.json").write_text(json.dumps(market_dict(), indent=1), encoding="utf-8")
    with open(out / "sample_bids.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["bid_id", "investor", "yield_pct", "quantity"], lineterminator="\n")
        w.writeheader()
        w.writerows(generate_bids(seed))
    (out / "sample_issue.json").write_text(json.dumps(SAMPLE_ISSUE, indent=1), encoding="utf-8")
