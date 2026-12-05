"""Portfolio pricing pipeline.

    parse row -> Bond (validated) -> schedule (memoised) -> CashflowSet
      -> target dirty price from the quote (clean / dirty / spread-over-curve / fair value)
      -> vectorised yield solve -> vectorised analytics -> Z-spread vs curve -> result row

Every stage before the batch solve runs per row inside a domain-error guard, so a bad
instrument yields a row with ``status=ERROR`` and a reason instead of aborting the run.
Results are emitted in input order and formatted at fixed precision, making the output
byte-for-byte reproducible.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .batch import BatchKernel, batch_curve_metrics
from .cashflows import CashflowSet, project
from .curve import price_on_curve
from .errors import BondEngineError, QuoteError
from .io import Instrument, MarketData, QuoteType, parse_instrument
from .pricing import Y_MAX, Y_MIN

PRICE_DP = 10  # decimals in output; well inside float64 precision for prices ~1e2


@dataclass
class _Prepared:
    row: int
    inst: Instrument
    cf: CashflowSet
    target_dirty: float  # NaN when the quote is a yield
    quoted_yield: float  # NaN unless quote is a yield


def _fmt(x: float, dp: int = PRICE_DP) -> str:
    return f"{x:.{dp}f}"


def _prepare(row: Mapping[str, str], i: int, market: MarketData) -> _Prepared:
    inst = parse_instrument(row, market)
    cal = market.calendars.get(inst.bond.calendar)
    cf = project(inst.bond, inst.settle, cal, inst.convention)
    q = inst.quote_value
    target, qy = float("nan"), float("nan")
    if inst.quote_type is QuoteType.CLEAN_PRICE:
        target = q + cf.accrued
    elif inst.quote_type is QuoteType.DIRTY_PRICE:
        target = q
    elif inst.quote_type is QuoteType.YIELD:
        qy = q / 100.0
        if not Y_MIN <= qy <= Y_MAX:
            raise QuoteError(f"quoted yield {q}% outside supported domain")
    elif inst.quote_type is QuoteType.SPREAD_BP:
        target = price_on_curve(cf, market.curve(inst.curve), q / 1e4)
    else:  # NONE: fair value on curve
        target = price_on_curve(cf, market.curve(inst.curve), 0.0)
    if inst.quote_type is not QuoteType.YIELD and not target > 0:
        raise QuoteError(f"quote implies non-positive dirty price {target:.6f}")
    return _Prepared(i, inst, cf, target, qy)


def price_portfolio(rows: Sequence[Mapping[str, str]], market: MarketData) -> list[dict[str, str]]:
    results: list[dict[str, str]] = [{} for _ in rows]
    prepared: list[_Prepared] = []
    for i, row in enumerate(rows):
        try:
            prepared.append(_prepare(row, i, market))
        except BondEngineError as exc:
            results[i] = {"bond_id": row.get("bond_id", ""), "status": "ERROR",
                          "error": f"{type(exc).__name__}: {exc}"}

    if prepared:
        kernel = BatchKernel([p.cf for p in prepared])
        targets = np.array([p.target_dirty for p in prepared])
        quoted = np.array([p.quoted_yield for p in prepared])
        solved, in_domain = kernel.solve_yield(targets)
        is_yield_quote = ~np.isnan(quoted)
        ytm = np.where(is_yield_quote, quoted, solved)
        ok = is_yield_quote | in_domain
        an = kernel.analytics(np.where(ok, ytm, 0.0))

        curve_rows = [j for j, p in enumerate(prepared) if p.inst.curve and ok[j]]
        fair_clean = np.full(len(prepared), np.nan)
        zspread = np.full(len(prepared), np.nan)
        if curve_rows:
            f, z = batch_curve_metrics(
                [prepared[j].cf for j in curve_rows],
                [market.curve(prepared[j].inst.curve) for j in curve_rows],
                an["dirty"][curve_rows],
            )
            fair_clean[curve_rows], zspread[curve_rows] = f, z

        for j, p in enumerate(prepared):
            bond_id = p.inst.bond.bond_id
            if not ok[j]:
                results[p.row] = {"bond_id": bond_id, "status": "ERROR",
                                  "error": "QuoteError: price implies a yield outside "
                                           f"[{Y_MIN:.0%}, {Y_MAX:.0%}]"}
                continue
            res = {
                "bond_id": bond_id,
                "status": "OK",
                "error": "",
                "settlement_date": p.inst.settle.isoformat(),
                "next_coupon_date": p.cf.next_coupon_date.isoformat(),
                "n_cashflows": str(len(p.cf.amounts)),
                "clean_price": _fmt(an["clean"][j]),
                "dirty_price": _fmt(an["dirty"][j]),
                "accrued": _fmt(an["accrued"][j]),
                "ytm_pct": _fmt(ytm[j] * 100.0),
                "macaulay_duration": _fmt(an["macaulay"][j]),
                "modified_duration": _fmt(an["modified"][j]),
                "convexity": _fmt(an["convexity"][j]),
                "dv01": _fmt(an["dv01"][j]),
                "yield_elasticity": _fmt(an["yield_elasticity"][j]),
            }
            if p.inst.curve:
                res["curve_fair_clean"] = _fmt(fair_clean[j])
                if np.isfinite(zspread[j]):
                    res["z_spread_bp"] = _fmt(zspread[j] * 1e4, 6)
                else:
                    res["error"] = "curve: price implies a Z-spread outside the supported domain"
            results[p.row] = res
    return results
