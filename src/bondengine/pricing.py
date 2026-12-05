"""Scalar pricing kernel: price <-> yield, accrued, duration, convexity, DV01, elasticity.

This is the *reference* path: one bond at a time, compensated summation (math.fsum),
a bracketed Newton solver that cannot diverge. The vectorised batch kernel in
``batch.py`` is tested for numerical parity against this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .cashflows import CashflowSet
from .errors import ConvergenceError, QuoteError

# Supported yield domain (annualised, decimal). The floor sits far below the most negative
# yields ever traded (~-1%) yet rejects garbage: at -50% a 30y annual bond "prices" at 1e9,
# so a fat-fingered quote would silently solve. The cap admits deeply distressed paper.
Y_MIN = -0.10
Y_MAX = 5.00
PRICE_TOL = 1e-12  # relative tolerance on dirty price
MAX_ITER = 200


@dataclass(frozen=True, slots=True)
class Analytics:
    ytm: float
    dirty: float
    clean: float
    accrued: float
    macaulay: float  # years
    modified: float
    convexity: float
    dv01: float  # price change per 100 face for a 1bp fall in yield
    yield_elasticity: float  # (dP/P) / (dy/y) = -modified * y


def _check_domain(cf: CashflowSet, y: float) -> float:
    if not math.isfinite(y) or not Y_MIN <= y <= Y_MAX:
        raise QuoteError(f"yield {y!r} outside supported domain [{Y_MIN}, {Y_MAX}]")
    return 1.0 + y / cf.k


def dirty_price(cf: CashflowSet, y: float) -> float:
    base = _check_domain(cf, y)
    return math.fsum(a * base ** (-t) for a, t in zip(cf.amounts, cf.times))


def _price_and_derivatives(cf: CashflowSet, y: float) -> tuple[float, float, float]:
    base = 1.0 + y / cf.k
    p_terms, d1_terms, d2_terms = [], [], []
    for a, t in zip(cf.amounts, cf.times):
        pv = a * base ** (-t)
        p_terms.append(pv)
        d1_terms.append(-t * pv)
        d2_terms.append(t * (t + 1.0) * pv)
    price = math.fsum(p_terms)
    d1 = math.fsum(d1_terms) / (cf.k * base)
    d2 = math.fsum(d2_terms) / (cf.k * cf.k * base * base)
    return price, d1, d2


def yield_from_dirty(cf: CashflowSet, target: float) -> float:
    """Solve dirty_price(cf, y) == target.

    Dirty price is strictly decreasing and convex in y (all flows are positive), so a
    root inside [Y_MIN, Y_MAX] is unique. Newton steps that leave the shrinking
    bracket are replaced by bisection: convergence is guaranteed, typically in 3-5 steps.
    """
    if not math.isfinite(target) or target <= 0:
        raise QuoteError(f"dirty price must be positive and finite, got {target!r}")
    lo, hi = Y_MIN, Y_MAX
    p_lo, p_hi = dirty_price(cf, lo), dirty_price(cf, hi)
    if not p_hi <= target <= p_lo:
        raise QuoteError(
            f"price {target:.6f} implies a yield outside [{Y_MIN:.0%}, {Y_MAX:.0%}] "
            f"(valid dirty-price range {p_hi:.6f} .. {p_lo:.6f})"
        )
    y = min(max(cf.guess, lo), hi)
    tol = PRICE_TOL * target
    for _ in range(MAX_ITER):
        price, d1, _ = _price_and_derivatives(cf, y)
        diff = price - target
        if abs(diff) <= tol:
            return y
        if diff > 0:
            lo = y  # price too high -> yield too low
        else:
            hi = y
        y_new = y - diff / d1 if d1 != 0 else 0.5 * (lo + hi)
        if not lo < y_new < hi:
            y_new = 0.5 * (lo + hi)
        if y_new == y or hi - lo <= 1e-16:
            return y_new
        y = y_new
    raise ConvergenceError(f"yield solver did not converge for target {target}")


def analytics(cf: CashflowSet, y: float) -> Analytics:
    _check_domain(cf, y)
    price, d1, d2 = _price_and_derivatives(cf, y)
    base = 1.0 + y / cf.k
    macaulay = math.fsum((t / cf.k) * a * base ** (-t) for a, t in zip(cf.amounts, cf.times)) / price
    modified = -d1 / price
    return Analytics(
        ytm=y,
        dirty=price,
        clean=price - cf.accrued,
        accrued=cf.accrued,
        macaulay=macaulay,
        modified=modified,
        convexity=d2 / price,
        dv01=-d1 * 1e-4,
        yield_elasticity=-modified * y,
    )
