"""The vectorised batch kernel must agree with the scalar reference kernel, and a bond's
result must not depend on what else is in the portfolio (order/composition independence)."""

import random

import numpy as np
import pytest

from bondengine.batch import BatchKernel, batch_curve_metrics
from bondengine.cashflows import project
from bondengine.curve import z_spread
from bondengine.datagen import generate_bond_rows, market_dict
from bondengine.engine import price_portfolio
from bondengine.io import market_from_dict, parse_instrument
from bondengine.pricing import analytics, dirty_price, yield_from_dirty

MARKET = market_from_dict(market_dict())


@pytest.fixture(scope="module")
def portfolio():
    rows = generate_bond_rows(600, seed=99, error_rate=0.0)
    insts = [parse_instrument(r, MARKET) for r in rows]
    cfs = [project(i.bond, i.settle, MARKET.calendars.get(i.bond.calendar), i.convention) for i in insts]
    return rows, insts, cfs


def test_batch_yield_and_analytics_match_scalar(portfolio):
    _, _, cfs = portfolio
    rng = np.random.default_rng(1)
    ys = rng.uniform(-0.01, 0.4, len(cfs))
    targets = np.array([dirty_price(cf, y) for cf, y in zip(cfs, ys)])
    kernel = BatchKernel(cfs)
    solved, ok = kernel.solve_yield(targets)
    assert ok.all()
    an = kernel.analytics(solved)
    for i, cf in enumerate(cfs):
        y_ref = yield_from_dirty(cf, float(targets[i]))
        assert abs(solved[i] - y_ref) < 1e-10
        ref = analytics(cf, y_ref)
        for key in ("dirty", "macaulay", "modified", "convexity", "dv01"):
            assert an[key][i] == pytest.approx(getattr(ref, key), rel=1e-8), key


def test_batch_flags_out_of_domain_prices(portfolio):
    _, _, cfs = portfolio
    targets = np.full(len(cfs), 1e9)
    targets[::2] = np.nan
    y, ok = BatchKernel(cfs).solve_yield(targets)
    assert not ok.any() and np.isnan(y).all()


def test_batch_z_spread_matches_scalar(portfolio):
    _, insts, cfs = portfolio
    curve = MARKET.curve("INR-GSEC")
    dirty = np.array([dirty_price(cf, 0.085) for cf in cfs])
    _, zs = batch_curve_metrics(cfs, [curve] * len(cfs), dirty)
    for i, cf in enumerate(cfs[:200]):
        assert abs(zs[i] - z_spread(cf, curve, float(dirty[i]))) < 1e-10


def test_results_independent_of_row_order(portfolio):
    rows, _, _ = portfolio
    base = {r["bond_id"]: r for r in price_portfolio(rows, MARKET)}
    shuffled = rows[:]
    random.Random(5).shuffle(shuffled)
    again = {r["bond_id"]: r for r in price_portfolio(shuffled[:300], MARKET)}
    for bid, r in again.items():
        assert r == base[bid]
