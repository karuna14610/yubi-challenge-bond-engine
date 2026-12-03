"""Scalar API on top of the batch kernel + analytic risk measures."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
import numpy as np

from .bond import Bond
from .batch import BondBatch, price_batch, yield_batch, _pv_and_slope


@dataclass(frozen=True)
class Quote:
    clean: float
    dirty: float
    accrued: float
    ytm: float


def accrued_interest(bond: Bond, settle: date) -> float:
    return bond.accrued_interest(settle)


def price_from_yield(bond: Bond, settle: date, ytm: float, clean: bool = True) -> float:
    return float(price_batch(BondBatch.from_bonds([bond], settle), np.array([ytm]), clean)[0])


def yield_from_price(bond: Bond, settle: date, price: float, clean: bool = True) -> float:
    y = yield_batch(BondBatch.from_bonds([bond], settle), np.array([price]), clean)[0]
    if np.isnan(y):
        raise ValueError("no yield in [-20%, 500%] reproduces the given price")
    return float(y)


def quote(bond: Bond, settle: date, ytm: float) -> Quote:
    b = BondBatch.from_bonds([bond], settle)
    dirty = float(price_batch(b, np.array([ytm]), clean=False)[0])
    return Quote(dirty - float(b.accrued[0]), dirty, float(b.accrued[0]), ytm)


def risk_measures(bond: Bond, settle: date, ytm: float) -> dict:
    """Analytic risk on DIRTY price (per 100 face).

    modified_duration = -P'/P ; macaulay = mod*(1+y/f) [years];
    convexity = P''/P ; dv01 = -P' * 1bp ; elasticity = (dP/P)/(dy/y) = P'*y/P.
    """
    b = BondBatch.from_bonds([bond], settle)
    y = np.array([ytm])
    f = float(b.freq[0])
    p, dp = _pv_and_slope(b.w, b.freq, b.cfs, y)
    # second derivative: sum t(t+1) CF v^-(t+2) / f^2
    v = 1.0 + ytm / f
    t = b.w[0] + np.arange(b.cfs.shape[1])
    d2p = float(np.sum(t * (t + 1) * b.cfs[0] * v ** (-t - 2))) / f ** 2
    P, dP = float(p[0]), float(dp[0])
    mod = -dP / P
    return {
        "dirty": P,
        "modified_duration": mod,
        "macaulay_duration": mod * v,
        "convexity": d2p / P,
        "dv01": -dP * 1e-4,
        "price_yield_elasticity": dP * ytm / P if ytm != 0 else float("nan"),
    }
