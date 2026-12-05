"""Price/yield/risk against published reference values and closed-form identities."""

from datetime import date

import pytest

from bondengine.cashflows import YieldConvention, project
from bondengine.daycount import DayCount
from bondengine.errors import QuoteError, SettlementError
from bondengine.pricing import analytics, dirty_price, yield_from_dirty
from conftest import CAL, make_bond


def ust_style(maturity: date, coupon: float):
    return make_bond(issue_date=date(2007, 11, 15), maturity_date=maturity, coupon_rate=coupon,
                     frequency=2, day_count=DayCount.THIRTY_360)


def test_matches_excel_price_reference():
    # Microsoft's documented example: PRICE(15-Feb-2008, 15-Nov-2017, 5.75%, 6.50%, 100, 2, basis 0) = 94.63436
    cf = project(ust_style(date(2017, 11, 15), 0.0575), date(2008, 2, 15), CAL)
    assert analytics(cf, 0.065).clean == pytest.approx(94.63436, abs=5e-6)


def test_matches_excel_yield_reference():
    # Microsoft's documented example: YIELD(15-Feb-2008, 15-Nov-2016, 5.75%, 95.04287, 100, 2, basis 0) = 6.50%
    cf = project(ust_style(date(2016, 11, 15), 0.0575), date(2008, 2, 15), CAL)
    assert yield_from_dirty(cf, 95.04287 + cf.accrued) == pytest.approx(0.065, abs=1e-7)


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("dc", [DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360, DayCount.THIRTY_E_360])
def test_par_bond_on_coupon_date_prices_at_100(freq, dc):
    b = make_bond(frequency=freq, day_count=dc, coupon_rate=0.0625)
    cf = project(b, date(2024, 1, 15), CAL)
    a = analytics(cf, 0.0625)
    assert a.accrued == 0.0
    assert a.clean == pytest.approx(100.0, abs=1e-10)


def test_mid_period_closed_form_when_yield_equals_coupon():
    # Street convention: with y == c the dirty price compounds from par: 100 * (1 + c/f) ** a
    b = make_bond()
    settle = date(2024, 4, 20)
    cf = project(b, settle, CAL)
    a = (settle - date(2024, 1, 15)).days / (date(2024, 7, 15) - date(2024, 1, 15)).days
    assert dirty_price(cf, 0.07) == pytest.approx(100 * 1.035 ** a, abs=1e-11)
    assert cf.accrued == pytest.approx(3.5 * a, abs=1e-13)


def test_zero_coupon_closed_form_and_duration():
    b = make_bond(coupon_rate=0.0, frequency=0, day_count=DayCount.ACT_365F)
    settle = date(2025, 3, 3)
    cf = project(b, settle, CAL)
    t = (date(2030, 1, 15) - settle).days / 365
    a = analytics(cf, 0.08)
    assert a.dirty == pytest.approx(100 / 1.08 ** t, rel=1e-14)
    assert a.macaulay == pytest.approx(t, rel=1e-14)
    assert a.modified == pytest.approx(t / 1.08, rel=1e-14)


def test_xirr_convention_uses_actual_payment_dates():
    b = make_bond(frequency=1, day_count=DayCount.ACT_ACT_ISDA, coupon_rate=0.074,
                  issue_date=date(2024, 3, 15), maturity_date=date(2029, 3, 15))
    settle = date(2025, 6, 10)
    cf = project(b, settle, CAL, YieldConvention.XIRR)
    expected = sum(a / 1.08 ** ((d - settle).days / 365) for a, d in zip(cf.amounts, cf.pay_dates))
    assert dirty_price(cf, 0.08) == pytest.approx(expected, rel=1e-14)
    # 2026-03-15 is a Sunday -> paid Monday 16th
    assert date(2026, 3, 16) in cf.pay_dates


def test_risk_measures_match_finite_differences():
    cf = project(make_bond(coupon_rate=0.055), date(2024, 5, 7), CAL)
    y, h = 0.071, 1e-5
    a = analytics(cf, y)
    up, dn, mid = dirty_price(cf, y + h), dirty_price(cf, y - h), dirty_price(cf, y)
    assert a.modified == pytest.approx((dn - up) / (2 * h) / mid, rel=1e-7)
    assert a.convexity == pytest.approx((up + dn - 2 * mid) / (h * h) / mid, rel=1e-4)
    assert a.dv01 == pytest.approx((dirty_price(cf, y - 1e-4) - dirty_price(cf, y + 1e-4)) / 2, rel=1e-6)
    assert a.yield_elasticity == pytest.approx(-a.modified * y)
    assert a.modified == pytest.approx(a.macaulay / (1 + y / 2), rel=1e-14)


@pytest.mark.parametrize("y", [-0.01, 0.0, 0.0001, 0.05, 0.25, 1.5])
def test_round_trip_including_negative_and_extreme_yields(y):
    cf = project(make_bond(), date(2024, 9, 1), CAL)
    assert yield_from_dirty(cf, dirty_price(cf, y)) == pytest.approx(y, abs=1e-12)


def test_unreachable_prices_rejected():
    cf = project(make_bond(), date(2024, 9, 1), CAL)
    for bad in (0.0, -5.0, float("nan"), float("inf"), 1e9, 1e-9):
        with pytest.raises(QuoteError):
            yield_from_dirty(cf, bad)
    with pytest.raises(QuoteError):
        dirty_price(cf, 7.0)


def test_settlement_outside_life_rejected():
    b = make_bond()
    with pytest.raises(SettlementError):
        project(b, date(2019, 12, 31), CAL)
    with pytest.raises(SettlementError):
        project(b, date(2030, 1, 15), CAL)


def test_accrued_resets_on_coupon_date_and_never_exceeds_coupon():
    b = make_bond(day_count=DayCount.THIRTY_360)
    assert project(b, date(2024, 7, 15), CAL).accrued == 0.0
    day_before = project(b, date(2024, 7, 14), CAL).accrued
    assert 0 < day_before < 3.5
