"""Vectorised pricing kernel (single source of truth for ALL price/yield maths).

Street-convention yield:  P_dirty = sum_j CF_j * (1 + y/f)^-(w + j),  j = 0..n-1
Summation is done column-by-column in a fixed order, so results are
bit-for-bit independent of batch size, padding and row position (determinism).
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from typing import Sequence, Tuple
import numpy as np

from .bond import Bond

Y_LO, Y_HI = -0.20, 5.0       # supported yield range for the solver


@dataclass
class BondBatch:
    w: np.ndarray          # (N,)  fraction of current period remaining
    freq: np.ndarray       # (N,)
    cfs: np.ndarray        # (N,M) cash amounts, zero padded
    accrued: np.ndarray    # (N,)

    @classmethod
    def from_bonds(cls, bonds: Sequence[Bond], settle: date) -> "BondBatch":
        rows = [b.pricing_inputs(settle) for b in bonds]
        m = max(len(r[1]) for r in rows)
        cfs = np.zeros((len(rows), m))
        for i, (_, a, _) in enumerate(rows):
            cfs[i, :len(a)] = a
        return cls(np.array([r[0] for r in rows]),
                   np.array([b.frequency for b in bonds], dtype=float),
                   cfs, np.array([r[2] for r in rows]))


def _pv_and_slope(w, f, cfs, y) -> Tuple[np.ndarray, np.ndarray]:
    """Dirty price and dP/dy, deterministic left-to-right accumulation."""
    v = 1.0 + y / f
    if np.any(v <= 0):
        raise ValueError("yield <= -frequency: discount base non-positive")
    d = 1.0 / v
    df = np.power(v, -w)
    pv = np.zeros_like(w)
    t_pv = np.zeros_like(w)
    for j in range(cfs.shape[1]):
        term = cfs[:, j] * df
        pv += term
        t_pv += (w + j) * term
        df = df * d
    return pv, -t_pv / (f * v)


def price_batch(batch: BondBatch, yields: np.ndarray, clean: bool = True) -> np.ndarray:
    pv, _ = _pv_and_slope(batch.w, batch.freq, batch.cfs, np.asarray(yields, dtype=float))
    return pv - batch.accrued if clean else pv


def yield_batch(batch: BondBatch, prices: np.ndarray, clean: bool = True,
                tol: float = 1e-13, max_iter: int = 100) -> np.ndarray:
    """Safeguarded Newton (bisection fallback). NaN for unsolvable rows."""
    target = np.asarray(prices, dtype=float) + (batch.accrued if clean else 0.0)
    n = len(target)
    lo = np.full(n, Y_LO)
    hi = np.full(n, Y_HI)
    p_lo, _ = _pv_and_slope(batch.w, batch.freq, batch.cfs, lo)
    p_hi, _ = _pv_and_slope(batch.w, batch.freq, batch.cfs, hi)
    ok = (target > 0) & (p_lo >= target) & (p_hi <= target)   # price is decreasing in y
    y = np.where(ok, 0.5 * (lo + hi), np.nan)
    # warm start: current-yield style guess is unnecessary; Newton is globally safe here
    done = ~ok
    for _ in range(max_iter):
        if done.all():
            break
        yy = np.where(done, 0.0, y)
        p, s = _pv_and_slope(batch.w, batch.freq, batch.cfs, yy)
        err = p - target
        conv = np.abs(err) <= tol * np.maximum(target, 1.0)
        newly = conv & ~done
        done = done | newly
        # tighten bracket (price decreasing in y)
        too_high_price = err > 0          # y too low
        lo = np.where(~done & too_high_price, yy, lo)
        hi = np.where(~done & ~too_high_price, yy, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = yy - err / s
        bad = ~np.isfinite(step) | (step <= lo) | (step >= hi)
        y_next = np.where(bad, 0.5 * (lo + hi), step)
        y = np.where(done, y, y_next)
    y = np.where(done, y, np.nan)
    return y
