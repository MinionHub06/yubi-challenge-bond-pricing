"""Throughput / latency benchmark on seeded synthetic portfolios."""

from __future__ import annotations

import os
import platform
import statistics
import time

import numpy as np

from .batch import BatchKernel
from .cashflows import project
from .datagen import generate_bond_rows, market_dict
from .engine import price_portfolio
from .io import market_from_dict, parse_instrument
from .pricing import analytics, dirty_price, yield_from_dirty


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def run_benchmark(n: int = 20_000, seed: int = 7, scalar_sample: int = 2_000) -> dict:
    market = market_from_dict(market_dict())
    rows = generate_bond_rows(n, seed, error_rate=0.0)

    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        res = price_portfolio(rows, market)
        runs.append(time.perf_counter() - t0)
    e2e = statistics.median(runs)
    ok = sum(r["status"] == "OK" for r in res)

    # Kernel-only: yield solve + analytics on prebuilt cash flows.
    cfs = []
    for r in rows:
        inst = parse_instrument(r, market)
        cfs.append(project(inst.bond, inst.settle, market.calendars.get(inst.bond.calendar), inst.convention))
    rng = np.random.default_rng(seed)
    ys = rng.uniform(0.01, 0.15, len(cfs))
    targets = np.array([dirty_price(cf, y) for cf, y in zip(cfs, ys)])
    kernel = BatchKernel(cfs)
    t0 = time.perf_counter()
    solved, _ = kernel.solve_yield(targets)
    kernel.analytics(solved)
    kernel_s = time.perf_counter() - t0
    max_err = float(np.nanmax(np.abs(solved - ys)))

    # Scalar reference latency per bond (solve + analytics).
    lat = []
    for cf, tgt in list(zip(cfs, targets))[:scalar_sample]:
        t = time.perf_counter_ns()
        analytics(cf, yield_from_dirty(cf, float(tgt)))
        lat.append((time.perf_counter_ns() - t) / 1e3)

    return {
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "cpu_count": os.cpu_count(),
        },
        "portfolio": {"bonds": n, "priced_ok": ok, "seed": seed},
        "end_to_end_s_median_of_3": round(e2e, 4),
        "end_to_end_bonds_per_s": round(n / e2e),
        "batch_kernel_s": round(kernel_s, 4),
        "batch_kernel_bonds_per_s": round(n / kernel_s),
        "batch_kernel_max_abs_yield_error": max_err,
        "scalar_latency_us": {
            "p50": round(statistics.median(lat), 2), "p99": round(_pct(lat, 0.99), 2),
            "max": round(max(lat), 2), "sample": len(lat),
        },
    }
