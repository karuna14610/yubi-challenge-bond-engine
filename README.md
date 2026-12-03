# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

## Run (one command, ~30 s end-to-end)
```
make run          # docker build + docker run: tests -> demo -> 100k-bond benchmark
```
No Docker? `pip install -r requirements.txt && make local`  ·  tests only: `make test`

Single bond via CLI:
```
PYTHONPATH=src python -m bondengine.cli data/sample_bond.json --settle 2025-06-02 --ytm 0.069
PYTHONPATH=src python -m bondengine.cli data/sample_bond.json --settle 2025-06-02 --price 102.5
```

## Execution flow
```
term sheet (Bond) ─► schedule (backward roll, EOM, BDC) ─► cash flows + accrued (day-count)
      │                                                         │
      └──────────── BondBatch (w, freq, padded CF matrix) ◄─────┘
                         │
          batch._pv_and_slope  (single deterministic kernel)
            ├─ price_batch  (yield -> clean/dirty)
            ├─ yield_batch  (safeguarded Newton + bisection)
            └─ pricing.risk_measures (duration, convexity, DV01, elasticity)
curve.py: zero curve -> curve price, z-spread     elasticity.py: demand elasticity (log-log OLS)
reference.py: 60-digit Decimal oracle used only by tests to prove numerical parity
```
## Layout
`src/bondengine/` engine · `tests/` 37 unit/edge/invariant tests · `Dockerfile` + `requirements.txt` (all pinned) · `SUBMISSION.md` write-up.

## Conventions (documented assumptions)
- Yield = street convention, periodic compounding at coupon frequency; fractional first period `w = days(settle,next)/days(prev,next)`.
- Day counts: ACT/360, ACT/365F, ACT/ACT ISDA, 30/360 US, 30E/360. Accrual dates are unadjusted; payment dates use the business-day convention (used by the curve pricer).
- Accrued = regular coupon x days(accrual start, settle) / days(prev, next) under the bond's day count. Short first coupons are pro-rated.
- Supported yield range for the solver: [-20%, 500%]. Out-of-range or invalid inputs raise `ValueError` (never silent garbage).
- "Price elasticity": both price-yield elasticity (per bond) and demand elasticity (log-log fit of quantity vs price) are provided.
