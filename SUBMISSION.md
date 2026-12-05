**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Om Nayak

**Institution & Roll Identifier:** VIT(Vellore)|23BCE0466

**GitHub Repository Link:** https://github.com/MinionHub06/yubi-challenge-bond-pricing.git

**Target Commit Hash:** 3297cd2fa5160ab3885d6e1654dcf673e37b23fc

### 1. Problem Definition
Price bonds **deterministically** at portfolio scale: term sheets (any day count, frequency, stub, EOM rule, holiday calendar) become cash flows, and quotes (clean, dirty, yield, spread) convert into each other and into risk. The engine also models the **price elasticity of demand**: how investor demand for an issue responds to price.

### 2. Solution Approach
1. The user supplies term sheets plus quotes (CSV) and market data (JSON: curves, holidays).
2. `make run` outputs, per bond: clean/dirty/accrued, YTM, durations, convexity, DV01, yield elasticity, curve fair value, Z-spread. Malformed rows get `ERROR` plus a reason, and the batch continues.
3. For a new issue, bids produce the clearing yield, an exact allotment and the demand elasticity.

**Trade-offs:**
- float64 with a Decimal test oracle, not Decimal everywhere: ~1e-12 error against a 1e-4 quote tick, proven by the oracle.
- Python + NumPy over Rust: defensible code, with a vectorised hot kernel.

### 3. User Interface
A CLI over CSV/JSON contracts with a console summary; a batch engine needs an API, not a GUI.

### 4. Architecture & Technical Approach
Every convention reduces to **dirty(y) = Σ aᵢ(1+y/k)^−tᵢ**:
- **STREET:** tᵢ = w+i, with w measured in ICMA notional periods. One function yields the accrued fraction, the exponent and short/long stub coupons, so they never disagree.
- **XIRR (SEBI convention):** k=1, tᵢ = days/365 to the adjusted payment date.
- **Curve:** linear in r·t (flat forwards, DF > 0); continuous Z-spread.
- **Solver:** price is strictly decreasing and convex in yield, so a bracketed Newton with bisection fallback always converges, typically in 3–5 steps.
- **Schedules:** rolled back from the maturity anchor, so there's no day drift. Generation is lazy, with an O(1) jump to the current period, so cost scales with remaining flows.
- **Batch kernel:** bonds are bucketed by cash-flow count with no padding. Padding alters a row's summation order, which would make results depend on the rest of the portfolio.
- **Book-building:** integer largest-remainder allotment; log-log OLS elasticity.

### 5. Invariants, Concurrency & Edge Conditions
**Tested invariants:**
- matches the 50-digit oracle to ≤1e-12 relative
- price→yield→price round-trips
- price is strictly decreasing in yield; DV01 and convexity are positive
- 0 ≤ accrued ≤ coupon
- clean price is continuous across coupon dates
- batch kernel equals scalar kernel (≤1e-10)
- output is byte-identical across processes and independent of row order
- allotment sums exactly to min(size, demand), never exceeds a bid, and is pro-rata at the margin

**Edge cases:** leap years, February month-end, 30/360 day-31 rules, stubs, off-grid first coupons, zero coupons, negative/extreme yields, matured settlement, holidays, impossible prices, malformed curves, fuzzed junk rows.

**Concurrency:** immutable, shared-nothing state makes process sharding safe.

### 6. Empirical Benchmarks
Environment: Docker `python:3.12.8-slim` (digest-pinned), NumPy 2.1.3, WSL2 x86-64, single thread; seeded synthetic portfolio, all conventions, 1–30y.

| Metric (100k bonds) | Result |
|---|---|
| End-to-end | **8,456 bonds/s** |
| Vectorised solve + analytics | **511,512 bonds/s** |
| Scalar latency | p50 **21 µs**, p99 230 µs |
| Max yield error | 3.5e-10 |
| Full container demo | ~15 s (limit 180 s) |

Also matches Microsoft's documented `PRICE`/`YIELD` examples and ISDA's ACT/ACT example.

### 7. Trade-Off Analysis & Scalability Limits
- **Lazy schedules over memoisation.** The LRU cache thrashed beyond 65k unique bonds and its memory grows with every bond. Lazy generation doubled cold throughput with flat memory.
- **Bucketing over padding:** slight overhead, guaranteed determinism.
- **At 10×:** per-row Python (parsing, date arithmetic) takes ~85% of the time, so 1M bonds would take ~2 min.

**Remediation:**
1. Shard bonds across processes. Results are per-bond, so output is unchanged.
2. Vectorise date arithmetic, or port `schedule`/`cashflows` to Rust (PyO3).
3. Arrow/Parquet streaming I/O; per-ISIN schedule cache for intraday re-pricing.

### 8. AI Assistance Audit Log
**Tools:** Claude (Claude Code, Opus 5.5) for code and tests; I reviewed and own every decision.

1. **Float coupons.** The AI wrote `100*r/f`, and `0.07*100 = 7.000000000000001`, so every coupon was off by an ulp. *Diagnosis:* an exact-3.5 coupon test failed. *Fix:* rational reconstruction (`Fraction.limit_denominator`) before scaling.
2. **Yield floor too wide.** With the AI's −50% floor, a fat-fingered price of 1e9 "solved" for a 30y bond. *Fix:* floor at −10%, which rejects garbage and still covers every traded negative yield.
3. **EOM misapplied.** `eom=True` on a mid-month maturity rolled the final coupon to Feb-29. Found by Hypothesis. *Fix:* EOM applies only to month-end maturities (ISDA).
4. **Cache thrash.** The AI's schedule `lru_cache` gave no speedup at 100k bonds. *Fix:* lazy generation.
