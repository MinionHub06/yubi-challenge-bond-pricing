from datetime import date
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.cashflows import project
from bondengine.curve import ZeroCurve, price_on_curve, z_spread
from bondengine.errors import MarketDataError
from conftest import CAL, make_bond

CURVE = ZeroCurve.from_lists("C", [0.5, 1, 2, 5, 10, 30], [0.050, 0.052, 0.055, 0.060, 0.064, 0.066])


def test_nodes_reproduced_exactly_and_df0_is_one():
    for t, r in zip(CURVE.tenors, CURVE.zero_rates):
        assert CURVE.zero_rate(t) == pytest.approx(r, abs=1e-15)
    assert CURVE.discount(0.0) == 1.0


@given(st.floats(0.0, 80.0))
def test_vector_and_scalar_interpolation_agree(t):
    assert CURVE.rt_array(np.array([t]))[0] == pytest.approx(CURVE._rt(t), abs=1e-14)
    assert 0.0 < CURVE.discount(t) <= 1.0


def test_flat_curve_matches_closed_form():
    flat = ZeroCurve.from_lists("F", [1.0], [0.06])
    cf = project(make_bond(), date(2024, 3, 1), CAL)
    expected = sum(a * math.exp(-0.06 * t) for a, t in zip(cf.amounts, cf.years))
    assert price_on_curve(cf, flat) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("s", [-0.004, 0.0, 0.0125, 0.08])
def test_z_spread_round_trip(s):
    cf = project(make_bond(), date(2024, 3, 1), CAL)
    assert z_spread(cf, CURVE, price_on_curve(cf, CURVE, s)) == pytest.approx(s, abs=1e-12)


@pytest.mark.parametrize("tenors,rates", [
    ([], []), ([1, 1], [0.05, 0.05]), ([2, 1], [0.05, 0.05]), ([0, 1], [0.05, 0.05]),
    ([1], [float("nan")]), ([1, 2], [0.05]), ([1], [1.5]),
])
def test_malformed_curves_rejected(tenors, rates):
    with pytest.raises(MarketDataError):
        ZeroCurve.from_lists("bad", tenors, rates)
