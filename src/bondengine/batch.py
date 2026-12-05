"""Vectorised batch kernel (NumPy) for portfolio-scale pricing.

Design choices:

* **Bucketing by cash-flow count, no padding.** Bonds are grouped by their number of
  remaining flows so each bucket is a dense (m x n) matrix. Padding to a common width
  would change the floating-point summation tree of a row depending on *which other
  bonds* happened to be in the batch, so a bond's result would depend on portfolio
  composition. With exact-width buckets a result depends only on the bond itself.
* **Chunking** bounds peak memory (rows x flows x 8 bytes x ~4 temporaries).
* **Same bracketed Newton algorithm** as the scalar reference, run on all active rows
  at once; converged rows drop out of the working set each iteration.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .cashflows import CashflowSet
from .curve import S_MAX, S_MIN, ZeroCurve
from .pricing import MAX_ITER, PRICE_TOL, Y_MAX, Y_MIN

CHUNK_ROWS = 16_384


@dataclass
class _Bucket:
    rows: np.ndarray  # original indices
    A: np.ndarray
    T: np.ndarray
    K: np.ndarray
    accrued: np.ndarray
    guess: np.ndarray


def _price(A: np.ndarray, T: np.ndarray, K: np.ndarray, y: np.ndarray) -> np.ndarray:
    base = 1.0 + y / K
    return (A * np.power(base[:, None], -T)).sum(axis=1)


class BatchKernel:
    def __init__(self, cfs: Sequence[CashflowSet]) -> None:
        self.n = len(cfs)
        groups: dict[int, list[int]] = {}
        for i, cf in enumerate(cfs):
            groups.setdefault(len(cf.amounts), []).append(i)
        self._buckets: list[_Bucket] = []
        for _, idx in sorted(groups.items()):
            for s in range(0, len(idx), CHUNK_ROWS):
                part = idx[s : s + CHUNK_ROWS]
                self._buckets.append(
                    _Bucket(
                        rows=np.asarray(part, dtype=np.int64),
                        A=np.array([cfs[i].amounts for i in part], dtype=np.float64),
                        T=np.array([cfs[i].times for i in part], dtype=np.float64),
                        K=np.array([cfs[i].k for i in part], dtype=np.float64),
                        accrued=np.array([cfs[i].accrued for i in part], dtype=np.float64),
                        guess=np.array([cfs[i].guess for i in part], dtype=np.float64),
                    )
                )

    # ------------------------------------------------------------------ pricing
    def dirty(self, y: np.ndarray) -> np.ndarray:
        out = np.full(self.n, np.nan)
        for b in self._buckets:
            out[b.rows] = _price(b.A, b.T, b.K, y[b.rows])
        return out

    # ------------------------------------------------------------------ solving
    def solve_yield(self, target_dirty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (yields, in_domain). Rows whose price is non-finite or implies a yield
        outside [Y_MIN, Y_MAX] get NaN and in_domain=False."""
        y_out = np.full(self.n, np.nan)
        ok_out = np.zeros(self.n, dtype=bool)
        for b in self._buckets:
            y, ok = _solve_bucket(b, target_dirty[b.rows])
            y_out[b.rows] = y
            ok_out[b.rows] = ok
        return y_out, ok_out

    # ---------------------------------------------------------------- analytics
    def analytics(self, y: np.ndarray) -> dict[str, np.ndarray]:
        keys = ("dirty", "clean", "accrued", "macaulay", "modified", "convexity", "dv01", "yield_elasticity")
        out = {k: np.full(self.n, np.nan) for k in keys}
        for b in self._buckets:
            yb = y[b.rows]
            base = 1.0 + yb / b.K
            pv = b.A * np.power(base[:, None], -b.T)
            price = pv.sum(axis=1)
            tpv = (b.T * pv).sum(axis=1)
            d1 = -tpv / (b.K * base)
            d2 = (b.T * (b.T + 1.0) * pv).sum(axis=1) / (b.K * b.K * base * base)
            modified = -d1 / price
            res = {
                "dirty": price,
                "clean": price - b.accrued,
                "accrued": b.accrued,
                "macaulay": tpv / b.K / price,
                "modified": modified,
                "convexity": d2 / price,
                "dv01": -d1 * 1e-4,
                "yield_elasticity": -modified * yb,
            }
            for k in keys:
                out[k][b.rows] = res[k]
        return out


def bracketed_newton(
    fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    guess: np.ndarray,
    target: np.ndarray,
    x_min: float,
    x_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised safeguarded Newton for a strictly *decreasing* price function.

    ``fn(rows, x)`` returns (price, d price / dx) for the given row subset. Each row keeps
    its own bracket [lo, hi]; Newton steps that leave it are replaced by bisection, so
    every row converges. Converged rows leave the working set. Returns (x, valid) where
    rows whose target lies outside [fn(x_max), fn(x_min)] are NaN / invalid.
    """
    m = target.shape[0]
    every = np.arange(m)
    lo = np.full(m, x_min)
    hi = np.full(m, x_max)
    with np.errstate(over="ignore", invalid="ignore"):
        p_lo, _ = fn(every, lo)
        p_hi, _ = fn(every, hi)
        valid = np.isfinite(target) & (target > 0) & (p_hi <= target) & (target <= p_lo)
    out = np.full(m, np.nan)
    done = ~valid
    x = np.clip(guess, x_min, x_max)
    tol = PRICE_TOL * np.where(valid, target, 1.0)

    for _ in range(MAX_ITER):
        idx = np.flatnonzero(~done)
        if idx.size == 0:
            break
        xa = x[idx]
        price, deriv = fn(idx, xa)
        diff = price - target[idx]
        conv = np.abs(diff) <= tol[idx]
        up = diff > 0  # price too high -> x too low -> raise lower bound
        lo_i = np.where(up, xa, lo[idx])
        hi_i = np.where(up, hi[idx], xa)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = xa - diff / deriv
        inside = (newton > lo_i) & (newton < hi_i)  # False for NaN/inf
        x_new = np.where(inside, newton, 0.5 * (lo_i + hi_i))
        stall = ~conv & ((x_new == xa) | (hi_i - lo_i <= 1e-16))

        out[idx[conv]] = xa[conv]
        out[idx[stall]] = x_new[stall]
        done[idx[conv | stall]] = True
        lo[idx], hi[idx], x[idx] = lo_i, hi_i, x_new

    # Bisection halves every bracket each step, so MAX_ITER=200 always suffices; a row
    # still open here would be a bug and is surfaced as NaN rather than a guess.
    return out, valid & np.isfinite(out)


def _solve_bucket(b: _Bucket, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    def fn(rows: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        K, T = b.K[rows], b.T[rows]
        base = 1.0 + y / K
        pv = b.A[rows] * np.power(base[:, None], -T)
        return pv.sum(axis=1), -(T * pv).sum(axis=1) / (K * base)

    return bracketed_newton(fn, b.guess, target, Y_MIN, Y_MAX)


def batch_curve_metrics(
    cfs: Sequence[CashflowSet], curves: Sequence[ZeroCurve], dirty: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised curve fair value (clean) and Z-spread for many bonds.

    Curve discount factors are computed once per cash flow, after which
    price(s) = sum_i (a_i * DF_i) * exp(-s * t_i) has the same shape as the yield problem
    and reuses :func:`bracketed_newton`. Returns (fair_clean, z_spread).
    """
    n = len(cfs)
    fair = np.full(n, np.nan)
    zs = np.full(n, np.nan)
    groups: dict[int, list[int]] = {}
    for i, cf in enumerate(cfs):
        groups.setdefault(len(cf.amounts), []).append(i)
    for _, idx in sorted(groups.items()):
        rows = np.asarray(idx, dtype=np.int64)
        Y = np.array([cfs[i].years for i in idx], dtype=np.float64)
        B = np.array(
            [np.asarray(cfs[i].amounts) * np.exp(-curves[i].rt_array(np.asarray(cfs[i].years))) for i in idx]
        )
        acc = np.array([cfs[i].accrued for i in idx])
        fair[rows] = B.sum(axis=1) - acc

        def fn(r: np.ndarray, s: np.ndarray, B=B, Y=Y) -> tuple[np.ndarray, np.ndarray]:
            pv = B[r] * np.exp(-s[:, None] * Y[r])
            return pv.sum(axis=1), -(Y[r] * pv).sum(axis=1)

        z, _ = bracketed_newton(fn, np.zeros(len(idx)), dirty[rows], S_MIN, S_MAX)
        zs[rows] = z
    return fair, zs
