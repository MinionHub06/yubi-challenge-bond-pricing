"""Book-building allotment invariants (exact integer arithmetic) and elasticity estimation."""

import math
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.demand import Bid, clear_issue, demand_schedule, estimate_elasticity
from bondengine.errors import AllotmentError

bid_lists = st.lists(
    st.tuples(st.integers(700, 760), st.integers(1, 5000)), min_size=1, max_size=60
).map(lambda xs: [Bid(f"b{i:03d}", f"inv{i % 7}", y / 10_000, q) for i, (y, q) in enumerate(xs)])


@given(bid_lists, st.integers(1, 100_000))
def test_allotment_invariants(bids, size):
    a = clear_issue(bids, size)
    total = sum(b.quantity for b in bids)
    assert a.total_allotted == sum(a.allotted.values()) == min(size, total)  # exact, no over-allocation
    for b in bids:
        got = a.allotted[b.bid_id]
        assert 0 <= got <= b.quantity  # never more than bid, never negative
        if b.yield_bid < a.clearing_yield:
            assert got == b.quantity  # inside the book: filled in full
        if b.yield_bid > a.clearing_yield:
            assert got == 0  # outside the book: nothing
    if total > size:
        marginal = [b for b in bids if b.yield_bid == a.clearing_yield]
        filled = sum(b.quantity for b in bids if b.yield_bid < a.clearing_yield)
        ratio = (size - filled) / sum(b.quantity for b in marginal)
        for b in marginal:  # pro-rata within one unit of rounding
            assert abs(a.allotted[b.bid_id] - ratio * b.quantity) < 1.0


@given(bid_lists, st.integers(1, 100_000), st.randoms(use_true_random=False))
def test_allotment_independent_of_submission_order(bids, size, rnd):
    shuffled = bids[:]
    rnd.shuffle(shuffled)
    assert clear_issue(bids, size).allotted == clear_issue(shuffled, size).allotted


def test_undersubscribed_issue_fills_everyone():
    bids = [Bid("a", "x", 0.07, 10), Bid("b", "y", 0.071, 20)]
    a = clear_issue(bids, 100)
    assert a.undersubscribed and a.allotted == {"a": 10, "b": 20}


def test_largest_remainder_tie_break_is_deterministic():
    bids = [Bid(f"b{i}", "x", 0.07, 1) for i in range(3)]
    assert clear_issue(bids, 2).allotted == {"b0": 1, "b1": 1, "b2": 0}


@pytest.mark.parametrize("bids,size", [
    ([], 10),
    ([Bid("a", "x", 0.07, 0)], 10),
    ([Bid("a", "x", 0.07, True)], 10),
    ([Bid("a", "x", float("nan"), 5)], 10),
    ([Bid("a", "x", 0.07, 5), Bid("a", "y", 0.07, 5)], 10),
    ([Bid("a", "x", 0.07, 5)], 0),
    ([Bid("a", "x", 0.07, 5)], 2.5),
])
def test_invalid_books_rejected(bids, size):
    with pytest.raises(AllotmentError):
        clear_issue(bids, size)


def test_elasticity_recovers_known_constant_elasticity():
    rng = random.Random(3)
    prices = [rng.uniform(90, 110) for _ in range(20)]
    qty = [5e6 * p ** -3.5 for p in prices]
    e = estimate_elasticity(prices, qty)
    assert e.elasticity == pytest.approx(-3.5, abs=1e-9)
    assert e.r_squared == pytest.approx(1.0) and e.std_error < 1e-6


def test_elasticity_degenerate_inputs_rejected():
    with pytest.raises(AllotmentError):
        estimate_elasticity([100, 101], [5, 6])
    with pytest.raises(AllotmentError):
        estimate_elasticity([100, 100, 100], [5, 6, 7])
    with pytest.raises(AllotmentError):
        estimate_elasticity([100, -1, 102], [5, 6, 7])


def test_demand_schedule_is_cumulative_and_monotone():
    bids = [Bid("a", "x", 0.072, 10), Bid("b", "x", 0.070, 5), Bid("c", "x", 0.072, 1)]
    assert demand_schedule(bids) == [(0.070, 5), (0.072, 16)]
    assert all(math.isfinite(y) for y, _ in demand_schedule(bids))
