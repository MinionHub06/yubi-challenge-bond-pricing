"""Day counts against the ISDA 2006 published examples and SIA 30/360 rules."""

from datetime import date

import pytest

from bondengine.daycount import DayCount, days_30_360_us, days_30e_360, year_fraction
from bondengine.errors import TermSheetError

D1, D2 = date(2003, 11, 1), date(2004, 5, 1)  # ISDA "Actual/Actual" paper example


def test_isda_paper_example_all_conventions():
    assert year_fraction(DayCount.ACT_ACT_ISDA, D1, D2) == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)
    assert year_fraction(DayCount.ACT_ACT_ISDA, D1, D2) == pytest.approx(0.497724380567, abs=1e-12)
    assert year_fraction(DayCount.ACT_ACT_ICMA, D1, D2, ref_start=D1, ref_end=D2, frequency=2) == 0.5
    assert year_fraction(DayCount.ACT_365F, D1, D2) == 182 / 365
    assert year_fraction(DayCount.ACT_360, D1, D2) == 182 / 360
    assert year_fraction(DayCount.THIRTY_360, D1, D2) == 0.5


def test_30_360_us_vs_30e_differ_on_d2_31():
    d1, d2 = date(2024, 1, 15), date(2024, 3, 31)
    assert days_30_360_us(d1, d2, eom=False) == 76  # D2 stays 31 because D1 < 30
    assert days_30e_360(d1, d2) == 75  # 30E always caps D2 at 30


def test_30_360_us_month_end_rules():
    assert days_30_360_us(date(2024, 1, 31), date(2024, 3, 31), eom=False) == 60
    # February month-end treated as day 30 only for EOM bonds
    assert days_30_360_us(date(2023, 2, 28), date(2023, 8, 31), eom=True) == 180
    assert days_30_360_us(date(2023, 2, 28), date(2023, 8, 28), eom=False) == 180
    assert days_30_360_us(date(2023, 2, 28), date(2024, 2, 29), eom=True) == 360


def test_act_act_isda_spans_leap_boundary():
    yf = year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 7, 1), date(2024, 7, 1))
    assert yf == pytest.approx(184 / 365 + 182 / 366, abs=1e-15)
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2024, 1, 1), date(2025, 1, 1)) == pytest.approx(1.0)


def test_zero_length_and_reversed():
    for dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA, DayCount.THIRTY_360):
        assert year_fraction(dc, D1, D1) == 0.0
        with pytest.raises(ValueError):
            year_fraction(dc, D2, D1)


def test_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, D1, D2)


@pytest.mark.parametrize("alias,expected", [
    ("act/365", DayCount.ACT_365F), ("30/360", DayCount.THIRTY_360), ("ACT/ACT", DayCount.ACT_ACT_ICMA),
    (" act/act-isda ", DayCount.ACT_ACT_ISDA), ("30E/360", DayCount.THIRTY_E_360),
])
def test_aliases(alias, expected):
    assert DayCount.parse(alias) is expected


def test_unknown_day_count_rejected():
    with pytest.raises(TermSheetError):
        DayCount.parse("ACT/999")
