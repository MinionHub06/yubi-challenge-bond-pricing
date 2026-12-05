"""Zero curve and curve-based valuation (fair value, Z-spread).

Interpolation is linear in ``r(t) * t`` (= -ln DF), i.e. piecewise-constant forward
rates. Unlike linear-in-zero-rate, this never manufactures forward-rate kinks between
nodes, and DF stays strictly positive for any input. Beyond the last node the last
forward is held flat; before the first node the first zero rate is held flat.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .cashflows import CashflowSet
from .errors import ConvergenceError, MarketDataError, QuoteError

S_MIN, S_MAX = -0.10, 5.00
MAX_ITER = 200


@dataclass(frozen=True)
class ZeroCurve:
    name: str
    tenors: tuple[float, ...]  # years, strictly increasing, > 0
    zero_rates: tuple[float, ...]  # continuously compounded, decimal

    def __post_init__(self) -> None:
        if not self.tenors or len(self.tenors) != len(self.zero_rates):
            raise MarketDataError(f"curve {self.name!r}: tenors and zero_rates must be non-empty and equal length")
        if any(not math.isfinite(x) for x in (*self.tenors, *self.zero_rates)):
            raise MarketDataError(f"curve {self.name!r}: non-finite node")
        if self.tenors[0] <= 0 or any(b <= a for a, b in zip(self.tenors, self.tenors[1:])):
            raise MarketDataError(f"curve {self.name!r}: tenors must be positive and strictly increasing")
        if any(not -0.5 < r < 1.0 for r in self.zero_rates):
            raise MarketDataError(f"curve {self.name!r}: zero rates must lie in (-50%, 100%)")

    @classmethod
    def from_lists(cls, name: str, tenors: Sequence[float], rates: Sequence[float]) -> "ZeroCurve":
        return cls(name, tuple(float(t) for t in tenors), tuple(float(r) for r in rates))

    def _rt(self, t: float) -> float:
        """Integrated rate r(t) * t."""
        ts, rs = self.tenors, self.zero_rates
        if t <= 0.0:
            return 0.0
        if t <= ts[0]:
            return rs[0] * t
        i = bisect_left(ts, t)
        if i < len(ts):
            t0, t1 = ts[i - 1], ts[i]
            y0, y1 = rs[i - 1] * t0, rs[i] * t1
            return y0 + (y1 - y0) * (t - t0) / (t1 - t0)
        if len(ts) == 1:
            return rs[0] * t
        t0, t1 = ts[-2], ts[-1]
        fwd = (rs[-1] * t1 - rs[-2] * t0) / (t1 - t0)
        return rs[-1] * t1 + fwd * (t - t1)

    @cached_property
    def _nodes(self) -> tuple[np.ndarray, np.ndarray, float]:
        ts = np.array((0.0, *self.tenors))
        ys = np.array((0.0, *(r * t for r, t in zip(self.zero_rates, self.tenors))))
        fwd = (ys[-1] - ys[-2]) / (ts[-1] - ts[-2])  # last forward; == r0 for a 1-node curve
        return ts, ys, float(fwd)

    def rt_array(self, t: np.ndarray) -> np.ndarray:
        """Vectorised ``_rt``: np.interp inside the nodes, flat last forward beyond them."""
        ts, ys, fwd = self._nodes
        out = np.interp(t, ts, ys)
        beyond = t > ts[-1]
        if beyond.any():
            out[beyond] = ys[-1] + fwd * (t[beyond] - ts[-1])
        return np.where(t > 0, out, 0.0)

    def discount(self, t: float) -> float:
        return math.exp(-self._rt(t))

    def zero_rate(self, t: float) -> float:
        return self._rt(t) / t if t > 0 else self.zero_rates[0]


def price_on_curve(cf: CashflowSet, curve: ZeroCurve, spread: float = 0.0) -> float:
    """Dirty price per 100 face, discounting on ``curve`` shifted by a flat continuous ``spread``."""
    return math.fsum(a * math.exp(-(curve._rt(t) + spread * t)) for a, t in zip(cf.amounts, cf.years))


def z_spread(cf: CashflowSet, curve: ZeroCurve, dirty: float) -> float:
    """Flat continuously-compounded spread over ``curve`` that reprices to ``dirty``."""
    if not math.isfinite(dirty) or dirty <= 0:
        raise QuoteError("dirty price must be positive")
    lo, hi = S_MIN, S_MAX
    if not price_on_curve(cf, curve, hi) <= dirty <= price_on_curve(cf, curve, lo):
        raise QuoteError("price implies a Z-spread outside [-1000bp, +50000bp]")
    s = 0.0
    tol = 1e-12 * dirty
    for _ in range(MAX_ITER):
        pvs = [a * math.exp(-(curve._rt(t) + s * t)) for a, t in zip(cf.amounts, cf.years)]
        price = math.fsum(pvs)
        diff = price - dirty
        if abs(diff) <= tol:
            return s
        if diff > 0:
            lo = s
        else:
            hi = s
        deriv = -math.fsum(t * pv for t, pv in zip(cf.years, pvs))
        s_new = s - diff / deriv if deriv != 0 else 0.5 * (lo + hi)
        if not lo < s_new < hi:
            s_new = 0.5 * (lo + hi)
        if s_new == s or hi - lo <= 1e-16:
            return s_new
        s = s_new
    raise ConvergenceError("z-spread solver did not converge")
