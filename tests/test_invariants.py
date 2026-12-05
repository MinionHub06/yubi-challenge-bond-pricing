"""Property-based invariants over randomly generated term sheets (all conventions,
all frequencies, stubs, EOM / non-EOM, any settlement date in the bond's life)."""

from datetime import timedelta

from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine.cashflows import YieldConvention, project
from bondengine.pricing import analytics, dirty_price, yield_from_dirty
from bondengine.schedule import build_schedule
from conftest import CAL, bonds_and_settle

yields = st.floats(-0.02, 0.60, allow_nan=False)
conventions = st.sampled_from(list(YieldConvention))


@given(bonds_and_settle(coupon_bearing=False))
def test_schedule_is_contiguous_and_covers_life(bs):
    bond, _ = bs
    periods = build_schedule(bond, CAL).periods
    assert periods[0].accrual_start == bond.issue_date
    assert periods[-1].accrual_end == bond.maturity_date
    assert all(a.accrual_end == b.accrual_start for a, b in zip(periods, periods[1:]))
    assert all(p.accrual_start < p.accrual_end for p in periods)
    assert all(p.coupon >= 0 for p in periods)
    assert all(p.payment_date >= p.accrual_end - timedelta(days=7) for p in periods)


@given(bonds_and_settle(coupon_bearing=False), conventions)
def test_accrued_bounded_by_period_coupon(bs, conv):
    bond, settle = bs
    cf = project(bond, settle, CAL, conv)
    sched = build_schedule(bond, CAL)
    period = sched.periods[sched.period_index(settle)]
    assert 0.0 <= cf.accrued <= period.coupon


@given(bonds_and_settle(coupon_bearing=False), conventions, yields)
def test_price_yield_round_trip(bs, conv, y):
    bond, settle = bs
    cf = project(bond, settle, CAL, conv)
    p = dirty_price(cf, y)
    assert abs(yield_from_dirty(cf, p) - y) <= 1e-9


@given(bonds_and_settle(coupon_bearing=False), conventions, yields, st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_and_risk_signs(bs, conv, y, dy):
    bond, settle = bs
    cf = project(bond, settle, CAL, conv)
    assert dirty_price(cf, y + dy) < dirty_price(cf, y)
    a = analytics(cf, y)
    assert a.dv01 > 0 and a.convexity > 0 and a.modified > 0
    assert abs(a.clean - (a.dirty - a.accrued)) <= 1e-12 * a.dirty
    last_years = cf.times[-1] / cf.k
    assert a.macaulay <= last_years * (1 + 1e-12)


@given(bonds_and_settle(), st.floats(0.0, 0.20))
def test_clean_price_continuous_across_coupon_date(bs, y):
    """Dirty price drops by the coupon on the coupon date; clean price must not jump."""
    bond, _ = bs
    sched = build_schedule(bond, CAL)
    assume(len(sched.periods) >= 2)
    cdate = sched.periods[0].accrual_end
    before = project(bond, cdate - timedelta(days=1), CAL)
    after = project(bond, cdate, CAL)
    assume(before.settle >= bond.issue_date)
    jump = abs(analytics(before, y).clean - analytics(after, y).clean)
    assert jump < 0.25
