# Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Karuna Singh
**Institution & Roll Identifier:** VIT Vellore | 23BCE0293
**GitHub Repository Link:** https://github.com/karuna14610/yubi-challenge-bond-engine
**Target Commit Hash:** [774b3830f9ce09d89ab3018a042903235ae85514]

## 1. Problem Definition
Price fixed-rate bonds deterministically and at high throughput from term sheets (coupon, frequency, day count, business-day/EOM rules, stubs, redemption) and market data (yield or zero curve): clean/dirty price, accrued interest, yield from price, risk (duration, convexity, DV01) and price elasticity.

## 2. Solution Approach with Use Case
1. User supplies a term sheet (JSON/Python `Bond`), settlement date and a yield *or* clean price.
2. Engine builds the schedule, cash flows and accrued interest, then returns clean, dirty, accrued, yield and risk figures (CLI or API).
3. Portfolios go through `BondBatch`, which prices 100k bonds in about 0.3 s.
4. Curve users get curve pricing and z-spread.

Trade-offs: one numpy kernel serves scalar and batch paths, so parity is guaranteed by construction; an independent Decimal oracle checks correctness. Floats were chosen over Decimal for speed, with error bounded at 1e-12 relative.

## 3. User Interface
CLI (`python -m bondengine.cli`) emitting JSON; Python API; `make run` demo report.

## 4. System Architecture & Technical Approach
Dirty price: P = Σ CF_j · (1 + y/f)^−(w+j), where w is the fraction of the current period remaining. Analytic derivatives give modified duration −P′/P, Macaulay = Mod·(1+y/f), convexity P″/P, DV01 = −P′·1bp, and elasticity P′·y/P. Yield solving uses Newton steps inside a maintained bracket, falling back to bisection, which is globally convergent because P is strictly decreasing in y. Curve: continuous zero rates, log-linear discount factors, flat extrapolation; z-spread by bisection. Demand elasticity: log-log OLS with standard error and R². Cash flows live in a zero-padded (N×M) matrix and are accumulated column by column, so each row sums in a fixed order regardless of batch composition.

## 5. Invariants, Concurrency & Edge Conditions
Invariants (37 tests): par bond = 100 on a coupon date; closed-form annuity and zero-coupon match; clean + accrued = dirty; 0 ≤ accrued ≤ coupon; price strictly decreasing and convex in yield; yield↔price round trip < 1e-10; float vs 60-digit Decimal < 1e-12 relative; analytics match finite differences; batch equals scalar bit-for-bit and is invariant to order, size and padding; identical hash across runs.
Edge cases: Feb-29 and EOM rolls, 30/360 Feb-end rules, ISDA ACT/ACT reference value, stub first coupon, last-period bonds, negative yields, settle at/after maturity or before issue, y ≤ −f, unsolvable prices (NaN row in batch, ValueError in scalar), invalid terms. No shared mutable state, so batches can be sharded across processes.

## 6. Empirical Benchmarks
Environment: sandbox x86_64, Python 3.12.3, numpy 2.5.4, single thread; 100,000 synthetic bonds (seed 7, all day counts, frequencies 1/2/4/12, up to 30y).
- Term-sheet compile: 12.4 s (8.0k bonds/s)
- Price kernel: 303 ms per 100k (330k bonds/s)
- Yield solve: 5.6 s for 100k, 0 unsolved, max round-trip error 8.3e-14
- Determinism digest of prices: `dee73ed604a01906`
- Full pipeline (tests + demo + benchmark): ~26 s.
Demand-elasticity demo: estimated −1.91 ± 0.12 against true −1.8. Figures vary by machine; re-run `make run`.

## 7. Trade-Off Analysis & Scalability Limits
- Memory vs speed: the padded CF matrix costs N×M×8 bytes (1M monthly 30y bonds ≈ 2.9 GB).
- Bit-exact results are guaranteed per platform/numpy build; different SIMD/libm `pow` implementations may differ in the last ulp.
- At 10× scale (1M bonds) the bottleneck is Python date arithmetic in term-sheet compile (~2 min). Remedy: precompute and cache schedules (Parquet), shard with multiprocessing, or port compile to Rust/Cython; chunk the matrix by tenor bucket. The kernel itself scales linearly (~3 s).
- Scope: fixed-rate bullet bonds only; no callable/amortising/floating features, no holiday calendars beyond weekends plus user-supplied dates.

## 8. AI Assistance Audit Log
Tool: Claude (Anthropic), the only AI tool used, for design, code and tests. No other LLMs or AI utilities were used.
Real issues found during construction:
1. A generated shell command used brace expansion under `sh`, creating a literal `{src` directory and no package folders; diagnosed from the failed file writes and fixed with explicit `mkdir`.
2. First `pricing_inputs` recomputed the schedule bracket three times per bond with a linear scan, making compile slow (17.5 s/100k). Fixed with one bisect and a single pass (12.4 s); the unchanged price digest confirmed results were preserved.
