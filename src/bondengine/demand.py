"""Price elasticity of demand and primary-issuance book building.

On a debt marketplace, demand for a new issue is a function of the price/yield offered.
This module (a) clears a uniform-yield book-built issue with exact integer allotment and
(b) estimates the price elasticity of demand from the resulting demand schedule.

Allotment uses only integer arithmetic, so its invariants hold *exactly*:
  * sum(allotted) == min(issue_size, total_demand)       (no over/under-allocation)
  * 0 <= allotted_i <= quantity_i                          (no double allocation)
  * every bid strictly below the clearing yield is filled in full; bids above get nothing
  * bids at the clearing yield are filled pro-rata (largest-remainder rounding, ties by bid_id)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .errors import AllotmentError


@dataclass(frozen=True, slots=True)
class Bid:
    bid_id: str
    investor: str
    yield_bid: float  # lowest yield (decimal) the investor accepts
    quantity: int  # units of face value


@dataclass(frozen=True)
class Allotment:
    clearing_yield: float
    allotted: dict[str, int]  # bid_id -> units
    issue_size: int
    total_demand: int
    total_allotted: int
    undersubscribed: bool

    @property
    def bid_to_cover(self) -> float:
        return self.total_demand / self.issue_size


@dataclass(frozen=True)
class ElasticityEstimate:
    elasticity: float  # d ln Q / d ln P
    intercept: float
    std_error: float
    r_squared: float
    n: int


def _validate(bids: Sequence[Bid], issue_size: int) -> None:
    if not isinstance(issue_size, int) or isinstance(issue_size, bool) or issue_size <= 0:
        raise AllotmentError("issue_size must be a positive integer")
    if not bids:
        raise AllotmentError("no bids")
    seen: set[str] = set()
    for b in bids:
        if b.bid_id in seen:
            raise AllotmentError(f"duplicate bid_id {b.bid_id!r}")
        seen.add(b.bid_id)
        if not isinstance(b.quantity, int) or isinstance(b.quantity, bool) or b.quantity <= 0:
            raise AllotmentError(f"bid {b.bid_id!r}: quantity must be a positive integer")
        if not math.isfinite(b.yield_bid) or not -0.5 < b.yield_bid < 5.0:
            raise AllotmentError(f"bid {b.bid_id!r}: yield outside (-50%, 500%)")


def clear_issue(bids: Sequence[Bid], issue_size: int) -> Allotment:
    _validate(bids, issue_size)
    ordered = sorted(bids, key=lambda b: (b.yield_bid, b.bid_id))
    total = sum(b.quantity for b in ordered)
    allotted = {b.bid_id: 0 for b in ordered}

    if total <= issue_size:
        for b in ordered:
            allotted[b.bid_id] = b.quantity
        return Allotment(ordered[-1].yield_bid, allotted, issue_size, total, total, total < issue_size)

    cum = 0
    clearing = ordered[-1].yield_bid
    for b in ordered:
        cum += b.quantity
        if cum >= issue_size:
            clearing = b.yield_bid
            break

    filled = 0
    marginal: list[Bid] = []
    for b in ordered:
        if b.yield_bid < clearing:
            allotted[b.bid_id] = b.quantity
            filled += b.quantity
        elif b.yield_bid == clearing:
            marginal.append(b)

    remaining = issue_size - filled  # 0 < remaining <= marginal demand, by construction
    marginal_qty = sum(b.quantity for b in marginal)
    shares = []
    for b in marginal:
        base, rem = divmod(remaining * b.quantity, marginal_qty)
        allotted[b.bid_id] = base
        shares.append((rem, b.bid_id))
    leftover = remaining - sum(allotted[b.bid_id] for b in marginal)
    for _, bid_id in sorted(shares, key=lambda s: (-s[0], s[1]))[:leftover]:
        allotted[bid_id] += 1

    return Allotment(clearing, allotted, issue_size, total, issue_size, False)


def demand_schedule(bids: Sequence[Bid]) -> list[tuple[float, int]]:
    """Cumulative demand at each distinct yield level: [(yield, units demanded at <= yield)]."""
    levels: dict[float, int] = {}
    for b in bids:
        levels[b.yield_bid] = levels.get(b.yield_bid, 0) + b.quantity
    out, cum = [], 0
    for y in sorted(levels):
        cum += levels[y]
        out.append((y, cum))
    return out


def estimate_elasticity(prices: Sequence[float], quantities: Sequence[float]) -> ElasticityEstimate:
    """OLS fit of ln Q = a + e ln P; returns the constant price elasticity ``e`` with its std error."""
    if len(prices) != len(quantities):
        raise AllotmentError("prices and quantities must have equal length")
    n = len(prices)
    if n < 3:
        raise AllotmentError("need at least 3 price levels to estimate elasticity")
    if any(not (math.isfinite(v) and v > 0) for v in (*prices, *quantities)):
        raise AllotmentError("prices and quantities must be positive and finite")
    xs = [math.log(p) for p in prices]
    ys = [math.log(q) for q in quantities]
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-24:
        raise AllotmentError("prices do not vary; elasticity is unidentified")
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ssr = math.fsum((y - intercept - slope * x) ** 2 for x, y in zip(xs, ys))
    sst = math.fsum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ssr / sst if sst > 0 else 1.0
    se = math.sqrt(ssr / (n - 2) / sxx)
    return ElasticityEstimate(slope, intercept, se, r2, n)
