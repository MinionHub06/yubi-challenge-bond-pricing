"""Exact-arithmetic oracle.

An *independent* implementation of street-convention ACT/ACT-ICMA pricing in 50-digit
Decimal arithmetic (its own schedule walk, its own exponents from integer day counts).
The float engine must agree to ~1e-12 relative on randomly generated bonds: this is
the numerical-parity invariant.
"""

from datetime import date, timedelta
from decimal import Decimal, getcontext

from hypothesis import given
from hypothesis import strategies as st

from bondengine.bond import Bond
from bondengine.cashflows import project
from bondengine.dates import add_months
from bondengine.daycount import DayCount
from bondengine.pricing import dirty_price
from conftest import CAL

getcontext().prec = 50


def oracle_dirty(maturity: date, coupon: Decimal, freq: int, settle: date, y: Decimal, eom: bool) -> Decimal:
    step = 12 // freq
    k = 0
    while add_months(maturity, -(k + 1) * step, eom) > settle:
        k += 1
    nxt = add_months(maturity, -k * step, eom)
    prev = add_months(maturity, -(k + 1) * step, eom)
    w = Decimal((nxt - settle).days) / Decimal((nxt - prev).days)
    c = Decimal(100) * coupon / freq
    base = 1 + y / freq
    total = Decimal(0)
    for i in range(k + 1):
        cf = c + (Decimal(100) if i == k else 0)
        total += cf / base ** (w + i)
    return total


@given(
    freq=st.sampled_from([1, 2, 4, 12]),
    years=st.integers(1, 30),
    coupon_bp=st.integers(0, 2000),
    yield_bp=st.integers(-200, 4000),
    settle_offset=st.integers(0, 10_000),
    maturity_day=st.integers(0, 3650),
)
def test_float_engine_matches_decimal_oracle(freq, years, coupon_bp, yield_bp, settle_offset, maturity_day):
    maturity = date(2030, 1, 1) + timedelta(days=maturity_day)
    issue = add_months(maturity, -12 * years)  # on-grid issue: regular schedule, no stub
    bond = Bond("O", issue, maturity, coupon_bp / 10_000, freq, DayCount.ACT_ACT_ICMA, eom=False)
    settle = issue + timedelta(days=settle_offset % (maturity - issue).days)
    cf = project(bond, settle, CAL)
    engine = dirty_price(cf, yield_bp / 10_000)
    exact = oracle_dirty(maturity, Decimal(coupon_bp) / 10_000, freq, settle, Decimal(yield_bp) / 10_000, False)
    assert abs(Decimal(engine) - exact) <= exact * Decimal("1e-12")
