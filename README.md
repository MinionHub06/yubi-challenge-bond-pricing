# Yubi Engineering Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput pricing engine for fixed-rate and zero-coupon bonds. It
turns term sheets plus market quotes into prices, yields, accrued interest and risk measures, and
it models the **price elasticity of demand** for primary issues through book-building.

## One-command run

```bash
make run
# equivalent, without make:
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```

The build installs hash-pinned dependencies and **runs the full test suite (99 tests)**. If any
invariant fails, no image is produced. The container then runs the end-to-end demo on the
bundled sample data in about 15 s:

1. prices 1,000 term sheets (including 26 deliberately malformed rows) and writes `out/results.csv`
2. clears a book-built new issue and estimates the price elasticity of demand
3. benchmarks 20,000 synthetic bonds

To get the artefacts on the host, mount `out/`. Mount `data/` as well to price your own files:

```bash
docker run --rm -v "$PWD/out:/app/out" -v "$PWD/data:/app/data" yubi-bond-engine price \
    --bonds data/sample_bonds.csv --market data/market.json --out out/results.csv
```

| Command | What it does |
|---|---|
| `price --bonds F.csv --market M.json --out R.csv` | Price a portfolio |
| `issue --issue I.json --bids B.csv --market M.json` | Book-build a new issue: clearing yield, allotment, elasticity |
| `bench --n 100000` | Throughput and latency benchmark (`make bench`) |
| `generate --n 1000 --seed 1` | Write fresh seeded sample data |
| `demo` | Default: price + issue + bench |

Without Docker (Python 3.12): `pip install -r requirements.in`, then `PYTHONPATH=src python -m pytest`
and `PYTHONPATH=src python -m bondengine demo`.

## Execution flow

```
 bonds.csv ─┐                                            ┌─► results.csv (input order, fixed 10dp)
 market.json┤                                            │
            ▼                                            │
   io.parse_instrument ──► Bond (validated, immutable)   │
            │                                            │
            ▼                                            │
   schedule.periods_from ── lazy: only periods after settlement, O(1) index jump
            │
            ▼
   cashflows.project ──► CashflowSet {a_i, t_i, k, accrued}   dirty(y) = Σ a_i (1+y/k)^-t_i
            │                    (rows failing above → status=ERROR + reason; batch continues)
            ▼
   quote → target dirty price  (clean+accrued | dirty | curve+spread | curve fair value)
            │
            ▼
   batch.BatchKernel  ── bucketed by cash-flow count, vectorised bracketed Newton
            │            yield solve → analytics → curve fair value & Z-spread
            ▼
   engine.price_portfolio ──────────────────────────────────────────────┘
```

| Module | Responsibility |
|---|---|
| `daycount.py` | 30/360 US (SIA EOM rules), 30E/360, ACT/360, ACT/365F, ACT/ACT-ISDA, ACT/ACT-ICMA |
| `calendar.py` | Holiday calendars; Following / Modified Following / Preceding / Unadjusted |
| `schedule.py` | Backward roll from maturity, short and long front stubs, EOM, `first_coupon_date` |
| `cashflows.py` | Reduces every convention to `(amounts, exponents, k)`; accrued interest |
| `pricing.py` | Scalar reference kernel: price↔yield, duration, convexity, DV01, yield elasticity |
| `batch.py` | Vectorised NumPy kernel plus a generic bracketed Newton solver |
| `curve.py` | Zero curve (log-linear DF, i.e. flat forwards), fair value, Z-spread |
| `demand.py`, `issuance.py` | Uniform-yield book-building with exact integer allotment; log-log demand elasticity |
| `engine.py`, `io.py`, `cli.py` | Pipeline, schemas, CLI |

## Input schema (`bonds.csv`)

Required: `bond_id, issue_date, maturity_date, coupon_rate` (percent), `frequency` (0/1/2/4/12), `day_count`.
Optional: `bdc, calendar, eom, redemption, first_coupon_date, settlement_date` (defaults to the market
file's date), `yield_convention` (`STREET` = periodic compounding; `XIRR` = annual effective on actual
payment dates, the SEBI convention for Indian corporate bonds), `curve`, `quote_type`
(`CLEAN_PRICE | DIRTY_PRICE | YIELD | SPREAD_BP | NONE`), `quote_value`.

`market.json`: `settlement_date`, `curves` (tenors in years, continuously-compounded zero rates),
`calendars` (holiday lists).

Output columns: clean, dirty, accrued, YTM, Macaulay and modified duration, convexity, DV01,
yield elasticity, curve fair value and Z-spread (bp). All amounts are per 100 face.

## Tests (`tests/`, 99 cases; property tests are derandomised so the suite is reproducible)

| File | What it proves |
|---|---|
| `test_daycount.py` | ISDA 2006 published examples, SIA 30/360 rules, leap-year spans |
| `test_schedule.py` | Regular schedules, short/long stubs with exact ICMA coupons, EOM, no day drift, business days, term-sheet validation |
| `test_pricing.py` | Microsoft's documented `PRICE`/`YIELD` examples, par identities, closed forms, finite-difference risk checks, negative and extreme yields |
| `test_oracle.py` | **Numerical parity** with an independent 50-digit `Decimal` implementation (≤1e-12 relative) |
| `test_invariants.py` | Hypothesis over all conventions: round-trip, monotonicity, 0 ≤ accrued ≤ coupon, clean-price continuity across coupon dates, schedule contiguity |
| `test_batch_parity.py` | Vectorised kernel = scalar kernel (≤1e-10); results independent of row order and portfolio mix |
| `test_curve.py` | Interpolation, closed forms, Z-spread round-trip, malformed curves |
| `test_demand.py` | Allotment invariants (exact sum, no over-allocation, pro-rata, order independence), elasticity recovery |
| `test_engine.py` | Hostile/fuzzed rows never crash the batch; every quote type reprices to its input; output byte-identical across processes |

See [SUBMISSION.md](SUBMISSION.md) for the design write-up, benchmarks and trade-offs.
