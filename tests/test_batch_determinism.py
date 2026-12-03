import hashlib
import numpy as np
from datetime import date
from bondengine import price_from_yield, yield_from_price
from bondengine.batch import BondBatch, price_batch, yield_batch
from bondengine.synthetic import make_bonds

S = date(2025, 6, 2)


def test_batch_equals_scalar_bit_for_bit():
    bonds, ytms = make_bonds(300, seed=21)
    batch = price_batch(BondBatch.from_bonds(bonds, S), np.array(ytms))
    scalar = np.array([price_from_yield(b, S, y) for b, y in zip(bonds, ytms)])
    assert np.array_equal(batch, scalar)


def test_result_independent_of_batch_order_size_and_padding():
    bonds, ytms = make_bonds(200, seed=22)
    full = price_batch(BondBatch.from_bonds(bonds, S), np.array(ytms))
    perm = np.random.default_rng(0).permutation(200)
    shuf = price_batch(BondBatch.from_bonds([bonds[i] for i in perm], S), np.array(ytms)[perm])
    assert np.array_equal(full[perm], shuf)
    half = price_batch(BondBatch.from_bonds(bonds[:57], S), np.array(ytms[:57]))
    assert np.array_equal(full[:57], half)


def test_run_to_run_determinism_hash():
    def h():
        bonds, ytms = make_bonds(1000, seed=23)
        p = price_batch(BondBatch.from_bonds(bonds, S), np.array(ytms))
        return hashlib.sha256(p.tobytes()).hexdigest()
    assert h() == h()


def test_vector_yield_solver_handles_mixed_and_bad_rows():
    bonds, ytms = make_bonds(300, seed=24)
    b = BondBatch.from_bonds(bonds, S)
    prices = price_batch(b, np.array(ytms))
    solved = yield_batch(b, prices)
    assert np.nanmax(np.abs(solved - np.array(ytms))) < 1e-10
    bad = prices.copy(); bad[3] = -1.0; bad[7] = 1e12
    out = yield_batch(b, bad)
    assert np.isnan(out[3]) and np.isnan(out[7]) and not np.isnan(out[0])


def test_extreme_distressed_and_high_premium_prices_solve():
    bonds, _ = make_bonds(50, seed=25)
    b = BondBatch.from_bonds(bonds, S)
    for target_y in (-0.05, 0.0, 0.5, 2.0):
        p = price_batch(b, np.full(50, target_y))
        assert np.nanmax(np.abs(yield_batch(b, p) - target_y)) < 1e-8
