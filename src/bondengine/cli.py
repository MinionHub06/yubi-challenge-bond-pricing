"""Command-line interface.

    python -m bondengine price    --bonds data/sample_bonds.csv --market data/market.json --out out/results.csv
    python -m bondengine issue    --issue data/sample_issue.json --bids data/sample_bids.csv --market data/market.json
    python -m bondengine bench    --n 20000 --out out/benchmark.json
    python -m bondengine generate --n 1000 --seed 20261206 --outdir data
    python -m bondengine demo     # price + issue + bench on the bundled sample data
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from . import __version__
from .bench import run_benchmark
from .datagen import write_sample_data
from .engine import price_portfolio
from .io import load_market, read_rows, write_results
from .issuance import run_issue

DATA = Path("data")
OUT = Path("out")


def _rule(title: str) -> None:
    print(f"\n{'=' * 78}\n {title}\n{'=' * 78}")


def cmd_price(bonds: Path, market_path: Path, out: Path, show: int = 8) -> int:
    t0 = time.perf_counter()
    rows = read_rows(bonds)
    market = load_market(market_path)
    results = price_portfolio(rows, market)
    write_results(out, results)
    elapsed = time.perf_counter() - t0
    status = Counter(r["status"] for r in results)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
    print(f"priced {len(results)} instruments in {elapsed * 1e3:.1f} ms  ->  {out}")
    print(f"status: {dict(status)}   output sha256[:16]={digest} (identical on every run)")
    hdr = f"{'bond_id':<10}{'clean':>13}{'accrued':>11}{'ytm%':>10}{'modDur':>9}{'convex':>10}{'dv01':>9}{'zspd bp':>10}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for r in [r for r in results if r["status"] == "OK"][:show]:
        z = r.get("z_spread_bp") or ""
        print(f"{r['bond_id']:<10}{float(r['clean_price']):>13.6f}{float(r['accrued']):>11.6f}"
              f"{float(r['ytm_pct']):>10.4f}{float(r['modified_duration']):>9.4f}"
              f"{float(r['convexity']):>10.3f}{float(r['dv01']):>9.5f}{(f'{float(z):.2f}' if z else '-'):>10}")
    errors = [r for r in results if r["status"] == "ERROR"]
    if errors:
        print(f"\n{len(errors)} rejected rows (engine kept running), e.g.:")
        for r in errors[:6]:
            print(f"  {r['bond_id']:<10} {r['error']}")
    return 0


def cmd_issue(issue: Path, bids: Path, market_path: Path, out: Path | None) -> int:
    spec = json.loads(issue.read_text(encoding="utf-8"))
    market = load_market(market_path)
    res = run_issue(spec, read_rows(bids), market)
    a = res.allotment
    print(f"issue {spec.get('bond_id')}: size {a.issue_size} units, demand {a.total_demand} "
          f"(bid-to-cover {a.bid_to_cover:.2f}x){'  UNDERSUBSCRIBED' if a.undersubscribed else ''}")
    print(f"clearing yield {a.clearing_yield * 100:.4f}%  ->  clean price {res.clean_price_at_clearing:.6f} "
          f"(coupon {spec.get('coupon_rate')}%)")
    print(f"allotted {a.total_allotted} units to {sum(1 for v in a.allotted.values() if v)} bids")
    if res.elasticity:
        e = res.elasticity
        print(f"price elasticity of demand: {e.elasticity:.2f} (s.e. {e.std_error:.2f}, R^2 {e.r_squared:.3f}, "
              f"{e.n} price levels) -> a 1% price cut raises demand ~{abs(e.elasticity):.1f}%")
    else:
        print(f"elasticity not estimable: {res.elasticity_error}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["bid_id", "allotted_units"])
            for bid_id in sorted(a.allotted):
                w.writerow([bid_id, a.allotted[bid_id]])
        print(f"allotment written to {out}")
    return 0


def cmd_bench(n: int, out: Path | None) -> int:
    report = run_benchmark(n=n)
    text = json.dumps(report, indent=2)
    print(text)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return 0


def cmd_demo(n_bench: int) -> int:
    t0 = time.perf_counter()
    _rule(f"bondengine {__version__} | 1/3  Portfolio pricing on sample term sheets")
    cmd_price(DATA / "sample_bonds.csv", DATA / "market.json", OUT / "results.csv")
    _rule("2/3  Primary issuance: book building + price elasticity of demand")
    cmd_issue(DATA / "sample_issue.json", DATA / "sample_bids.csv", DATA / "market.json", OUT / "allotment.csv")
    _rule(f"3/3  Benchmark ({n_bench:,} synthetic bonds)")
    cmd_bench(n_bench, OUT / "benchmark.json")
    print(f"\ndemo finished in {time.perf_counter() - t0:.1f}s; artefacts in {OUT}/")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondengine", description="Deterministic bond pricing engine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("price")
    p.add_argument("--bonds", type=Path, default=DATA / "sample_bonds.csv")
    p.add_argument("--market", type=Path, default=DATA / "market.json")
    p.add_argument("--out", type=Path, default=OUT / "results.csv")
    p = sub.add_parser("issue")
    p.add_argument("--issue", type=Path, default=DATA / "sample_issue.json")
    p.add_argument("--bids", type=Path, default=DATA / "sample_bids.csv")
    p.add_argument("--market", type=Path, default=DATA / "market.json")
    p.add_argument("--out", type=Path, default=OUT / "allotment.csv")
    p = sub.add_parser("bench")
    p.add_argument("--n", type=int, default=20_000)
    p.add_argument("--out", type=Path, default=OUT / "benchmark.json")
    p = sub.add_parser("generate")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--outdir", type=Path, default=DATA)
    p = sub.add_parser("demo")
    p.add_argument("--bench-n", type=int, default=20_000)
    a = ap.parse_args(argv)

    if a.cmd == "price":
        return cmd_price(a.bonds, a.market, a.out)
    if a.cmd == "issue":
        return cmd_issue(a.issue, a.bids, a.market, a.out)
    if a.cmd == "bench":
        return cmd_bench(a.n, a.out)
    if a.cmd == "generate":
        write_sample_data(a.outdir, a.n, a.seed)
        print(f"wrote sample data to {a.outdir}/")
        return 0
    return cmd_demo(a.bench_n)


if __name__ == "__main__":
    sys.exit(main())
