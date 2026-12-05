"""Primary issuance: book-build a new bond, price it at the clearing yield, and measure
the price elasticity of investor demand from the order book."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .cashflows import YieldConvention, project
from .dates import parse_date
from .demand import Allotment, Bid, ElasticityEstimate, clear_issue, demand_schedule, estimate_elasticity
from .errors import AllotmentError, TermSheetError
from .io import MarketData, parse_bond
from .pricing import analytics


@dataclass(frozen=True)
class IssueResult:
    allotment: Allotment
    clean_price_at_clearing: float
    elasticity: ElasticityEstimate | None
    elasticity_error: str
    schedule: list[tuple[float, int, float]]  # (yield, cumulative demand, clean price)


def parse_bids(rows: Sequence[Mapping[str, str]]) -> list[Bid]:
    bids = []
    for r in rows:
        try:
            bids.append(Bid(r["bid_id"], r.get("investor", ""), float(r["yield_pct"]) / 100.0, int(r["quantity"])))
        except (KeyError, ValueError) as exc:
            raise AllotmentError(f"malformed bid row {dict(r)}: {exc}") from exc
    return bids


def run_issue(spec: Mapping[str, object], bid_rows: Sequence[Mapping[str, str]], market: MarketData) -> IssueResult:
    try:
        size = int(spec["issue_size_units"])  # type: ignore[arg-type]
    except (KeyError, ValueError, TypeError):
        raise TermSheetError("issue spec needs integer issue_size_units") from None
    row = {k: str(v) for k, v in spec.items()}
    bond = parse_bond(row)
    settle = parse_date(row["settlement_date"]) if row.get("settlement_date") else bond.issue_date
    convention = YieldConvention.parse(row.get("yield_convention") or "STREET")
    cf = project(bond, settle, market.calendars.get(bond.calendar), convention)

    bids = parse_bids(bid_rows)
    allot = clear_issue(bids, size)
    clean = analytics(cf, allot.clearing_yield).clean

    sched = [(y, q, analytics(cf, y).clean) for y, q in demand_schedule(bids)]
    est, err = None, ""
    try:
        est = estimate_elasticity([p for _, _, p in sched], [q for _, q, _ in sched])
    except AllotmentError as exc:
        err = str(exc)
    return IssueResult(allot, clean, est, err, sched)
