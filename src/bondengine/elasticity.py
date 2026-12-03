"""Price elasticity.

Two meanings are supported (the brief says "price elasticity of demand"):
 1. price_yield_elasticity: (dP/P)/(dy/y) for a bond - see pricing.risk_measures.
 2. demand_elasticity: log-log OLS of order quantity on price, i.e. the
    primary/secondary-market demand elasticity  e = dlnQ/dlnP.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass(frozen=True)
class DemandFit:
    elasticity: float
    intercept: float
    r2: float
    stderr: float
    n: int


def demand_elasticity(prices: Sequence[float], quantities: Sequence[float]) -> DemandFit:
    p = np.asarray(prices, dtype=float)
    q = np.asarray(quantities, dtype=float)
    if p.shape != q.shape or p.size < 3:
        raise ValueError("need >= 3 paired observations")
    if np.any(p <= 0) or np.any(q <= 0):
        raise ValueError("prices and quantities must be strictly positive")
    x, y = np.log(p), np.log(q)
    xm, ym = x.mean(), y.mean()
    sxx = float(np.sum((x - xm) ** 2))
    if sxx == 0.0:
        raise ValueError("prices have no variation")
    slope = float(np.sum((x - xm) * (y - ym)) / sxx)
    icpt = float(ym - slope * xm)
    resid = y - (icpt + slope * x)
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else 1.0
    se = float(np.sqrt(sse / (p.size - 2) / sxx))
    return DemandFit(slope, icpt, r2, se, int(p.size))


def revenue_optimal_direction(e: float) -> str:
    """|e|>1 elastic: lowering price raises revenue; |e|<1 inelastic: raising price does."""
    return "lower price" if abs(e) > 1 else ("raise price" if abs(e) < 1 else "unit elastic")
