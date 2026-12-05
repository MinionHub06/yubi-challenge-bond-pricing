from __future__ import annotations

from datetime import date, timedelta

import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from bondengine.bond import Bond
from bondengine.calendar import WEEKENDS_ONLY
from bondengine.daycount import DayCount

# Derandomised: property tests explore the same examples on every run, so the suite
# itself is deterministic (a requirement for a frozen-commit evaluation).
settings.register_profile(
    "repro", derandomize=True, deadline=None, max_examples=150,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("repro")

CAL = WEEKENDS_ONLY


@pytest.fixture
def cal():
    return CAL


def make_bond(**kw) -> Bond:
    base = dict(
        bond_id="T", issue_date=date(2020, 1, 15), maturity_date=date(2030, 1, 15),
        coupon_rate=0.07, frequency=2, day_count=DayCount.ACT_ACT_ICMA,
    )
    base.update(kw)
    return Bond(**base)


@st.composite
def bonds_and_settle(draw, coupon_bearing: bool = True):
    """Random *valid* bond + a settlement date strictly inside its life."""
    freq = draw(st.sampled_from([1, 2, 4, 12] if coupon_bearing else [0, 1, 2, 4, 12]))
    dc = draw(st.sampled_from(list(DayCount)))
    issue = date(2000, 1, 1) + timedelta(days=draw(st.integers(0, 365 * 30)))
    tenor_days = draw(st.integers(40, 365 * (30 if freq != 12 else 15)))
    maturity = issue + timedelta(days=tenor_days)
    coupon = 0.0 if freq == 0 else draw(st.floats(0.0, 0.25, allow_nan=False))
    eom = draw(st.sampled_from([None, True, False]))
    bond = Bond("H", issue, maturity, coupon, freq, dc, eom=eom)
    settle = issue + timedelta(days=draw(st.integers(0, tenor_days - 1)))
    return bond, settle
