"""End-to-end pipeline: invariants -> tests -> sample pricing -> benchmark. (<3 min)"""
from __future__ import annotations
import hashlib, json, platform, subprocess, sys, time
from datetime import date
from pathlib import Path
import numpy as np

from . import Bond, DayCount, DiscountCurve, risk_measures
from .batch import BondBatch, price_batch, yield_batch
from .curve import clean_price_curve, solve_z_spread
from .elasticity import demand_elasticity
from .synthetic import make_bonds

ROOT = Path(__file__).resolve().parents[2]
SETTLE = date(2025, 6, 2)


def section(t): print(f"\n=== {t} ===")


def run_tests() -> bool:
    section("1. Invariant & unit test suite")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT)
    return r.returncode == 0


def sample_demo():
    section("2. Sample term sheet (user view)")
    b = Bond("IN-GSEC-7.25-2035", 0.0725, 2, date(2020, 6, 15), date(2035, 6, 15), DayCount.THIRTY_360_US)
    y = 0.0690
    from . import price_from_yield, yield_from_price, accrued_interest
    clean = price_from_yield(b, SETTLE, y)
    print(f"bond={b.bond_id} settle={SETTLE} ytm={y:.4%}")
    print(f"clean={clean:.6f} accrued={accrued_interest(b, SETTLE):.6f} roundtrip_ytm={yield_from_price(b, SETTLE, clean):.8%}")
    print("risk:", {k: round(v, 6) for k, v in risk_measures(b, SETTLE, y).items()})
    curve = DiscountCurve(SETTLE, [0.5, 1, 2, 5, 10, 20], [0.058, 0.060, 0.0625, 0.066, 0.069, 0.071])
    cp = clean_price_curve(b, SETTLE, curve)
    print(f"curve clean (zero spread)={cp:.6f}  z-spread for 98.50 = {solve_z_spread(b, SETTLE, curve, 98.5)*1e4:.2f} bp")
    section("3. Demand elasticity (synthetic order book, true e=-1.8)")
    rng = np.random.default_rng(11)
    p = rng.uniform(95, 105, 200)
    q = 1e6 * (p / 100) ** -1.8 * np.exp(rng.normal(0, 0.05, 200))
    fit = demand_elasticity(p, q)
    print(f"estimated elasticity={fit.elasticity:.3f} +/- {fit.stderr:.3f} (R2={fit.r2:.3f})")


def benchmark(n=100_000):
    section(f"4. Benchmark: {n:,} bonds, mixed conventions (seed=7)")
    bonds, ytms = make_bonds(n)
    t0 = time.perf_counter(); batch = BondBatch.from_bonds(bonds, SETTLE); t1 = time.perf_counter()
    y = np.array(ytms)
    reps = 5
    t2 = time.perf_counter()
    for _ in range(reps): clean = price_batch(batch, y)
    t3 = time.perf_counter()
    solved = yield_batch(batch, clean)
    t4 = time.perf_counter()
    err = np.nanmax(np.abs(solved - y))
    digest = hashlib.sha256(clean.tobytes()).hexdigest()[:16]
    print(f"env: python {platform.python_version()}, numpy {np.__version__}, {platform.machine()}, single thread")
    print(f"term-sheet compile: {t1-t0:.2f}s ({n/(t1-t0):,.0f} bonds/s)")
    print(f"price kernel: {(t3-t2)/reps*1e3:.1f} ms per {n:,} ({n*reps/(t3-t2):,.0f} bonds/s)")
    print(f"yield solve: {t4-t3:.2f}s, unsolved={int(np.isnan(solved).sum())}, max |y_roundtrip - y| = {err:.2e}")
    print(f"determinism digest (sha256 of prices): {digest}")


if __name__ == "__main__":
    ok = run_tests()
    sample_demo()
    benchmark()
    sys.exit(0 if ok else 1)
