# Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Karuna Singh
**Institution & Roll Identifier:** VIT Vellore | 23BCE0293
**GitHub Repository Link:** https://github.com/karuna14610/yubi-challenge-bond-engine
**Target Commit Hash:** [75913130ed9d8e4b589ef54dbda29b49aa013ecb]

## 1. Problem Definition
Price fixed-rate bonds deterministically and at high throughput from term sheets (coupon, frequency, day count, business-day/EOM rules, stubs, redemption) and market data (yield or zero curve): clean/dirty price, accrued interest, yield from price, risk (duration, convexity, DV01, key-rate DV01) and price elasticity of demand.

## 2. Solution Approach with Use Case
1. A user supplies a term sheet (JSON/Python `Bond`), settlement date and a yield *or* clean price; the engine returns clean, dirty, accrued, yield and risk (CLI or API).
2. Portfolios go through `BondBatch`: 100k bonds priced in about 0.3 s.
3. Curve users get curve pricing, z-spread and key-rate DV01.
4. Indian-market users get XIRR yield, the convention domestic platforms quote.
5. Issuers get book-building: from investor bids, the lowest cutoff yield covering the issue size, pro-rata allocation, par coupon and demand elasticity. This is where "price elasticity of demand" is used.

Trade-offs: one numpy kernel serves scalar and batch paths, so parity holds by construction, while an independent Decimal oracle checks correctness. Floats over Decimal for speed, with error bounded at 1e-12 relative.

## 3. User Interface
CLI (`python -m bondengine.cli`) emitting JSON; Python API; `make run` demo report.

## 4. System Architecture & Technical Approach
Dirty price P = Σ CF_j·(1+y/f)^−(w+j), w = fraction of current period remaining. Analytic derivatives: modified duration −P′/P, Macaulay = Mod·(1+y/f), convexity P″/P, DV01 = −P′·1bp, elasticity P′·y/P. Yield solving: Newton inside a maintained bracket with bisection fallback, globally convergent since P is strictly decreasing in y. Curve: continuous zero rates, log-linear discount factors, value at settlement = ΣCF·DF(pay)/DF(settle). XIRR solves dirty = ΣCF/(1+r)^(days/365). Book-building sorts bids by yield and fills tiers using exact `fsum` sums; demand elasticity is a log-log OLS of cumulative demand on price. Cash flows sit in a zero-padded N×M matrix summed column by column, so each row's arithmetic is independent of batch composition.

## 5. Invariants, Concurrency & Edge Conditions
51 tests. Pricing: par bond = 100; closed forms match; clean + accrued = dirty; 0 ≤ accrued ≤ coupon; price strictly decreasing and convex; yield round trip < 1e-10; float vs 60-digit Decimal < 1e-12 relative; analytics match finite differences; batch equals scalar bit-for-bit, independent of order/size/padding; identical hash across runs. Book: cutoff is minimal, allocations sum to size, strictly better bids fully filled, worse bids zero, pro-rata in the marginal tier, order-independent, par coupon prices at par. Risk: key-rate DV01 sums to parallel DV01. XIRR equals street yield for annual ACT/365 without leap days.
Edge cases: Feb-29/EOM rolls, 30/360 Feb-end rules, ISDA reference value, stubs, last-period bonds, negative yields, settle at/after maturity, y ≤ −f, unsolvable prices, ties and undersubscribed books, invalid terms. No shared mutable state, so batches shard across processes.

## 6. Empirical Benchmarks
Environment: sandbox x86_64, Python 3.12.3, numpy 2.5.4, single thread; 100,000 synthetic bonds (seed 7, all day counts, frequencies 1/2/4/12, up to 30y).
- Term-sheet compile: 10.1 s (9.9k bonds/s)
- Price kernel: 288 ms per 100k (348k bonds/s)
- Yield solve: 5.3 s, 0 unsolved, max round-trip error 8.3e-14
- Price digest `dee73ed604a01906`; full pipeline ~24 s.
Figures vary by machine; re-run `make run`.

## 7. Trade-Off Analysis & Scalability Limits
- Memory vs speed: the padded matrix costs N×M×8 bytes (1M monthly 30y bonds ≈ 2.9 GB); chunk by tenor bucket.
- Bit-exactness is guaranteed per platform/numpy build; other SIMD/libm `pow` may differ in the last ulp.
- At 10× scale the bottleneck is Python date arithmetic in term-sheet compile (~100 s per 1M). Remedy: cache schedules (Parquet), shard with multiprocessing, or port to Rust/Cython. The kernel scales linearly (~3 s).
- Scope: fixed-rate bullet bonds; no callable/floating/amortising; calendars are weekends plus user-supplied holidays.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic), the only AI tool used, for design, code and tests.
1. **Logic bug:** the AI's curve pricer discounted cash flows to the curve date, not to settlement. A zero-coupon test with settlement one year after the curve date failed (74.07 vs expected 78.65). Fixed by dividing by DF(settle); it had been invisible because the demo used valuation = settlement.
2. Its first `pricing_inputs` recomputed the schedule bracket three times per bond (17.5 s compile); fixed with one bisect pass, and an unchanged price digest confirmed results were preserved.
3. A generated shell command used brace expansion under `sh`, creating a literal `{src` folder; fixed with explicit `mkdir`.
