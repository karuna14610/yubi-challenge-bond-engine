"""Primary-market book-building: where price elasticity of demand is actually used.

Each bid = (investor, minimum yield demanded, face amount). If the issuer sets the cutoff
yield c, every bid with yield <= c is willing to buy. The issuer picks the LOWEST cutoff
whose demand covers the issue size, allocating pro-rata inside the marginal tier.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, replace
from datetime import date
from typing import List, Sequence, Tuple

from .bond import Bond
from .elasticity import DemandFit, demand_elasticity
from .pricing import price_from_yield, yield_from_price


class UndersubscribedError(ValueError):
    pass


@dataclass(frozen=True)
class Bid:
    investor: str
    yield_: float
    amount: float


@dataclass(frozen=True)
class BookResult:
    cutoff_yield: float
    demand_at_cutoff: float
    oversubscription: float
    allocations: Tuple[float, ...]       # aligned with the input bid order


def build_book(bids: Sequence[Bid], size: float) -> BookResult:
    if size <= 0:
        raise ValueError("issue size must be positive")
    for b in bids:
        if not (b.amount > 0 and math.isfinite(b.yield_) and math.isfinite(b.amount)):
            raise ValueError(f"invalid bid {b!r}")
    tiers = {}
    for i, b in enumerate(bids):
        tiers.setdefault(b.yield_, []).append(i)
    cum = 0.0
    alloc = [0.0] * len(bids)
    for y in sorted(tiers):
        idx = tiers[y]
        tier_amt = math.fsum(sorted(bids[i].amount for i in idx))   # order-independent
        if math.fsum([cum, tier_amt]) >= size:
            ratio = min(1.0, (size - cum) / tier_amt)
            for i in idx:
                alloc[i] = bids[i].amount * ratio
            for yy in tiers:
                if yy < y:
                    for i in tiers[yy]:
                        alloc[i] = bids[i].amount
            total = math.fsum([cum, tier_amt])
            return BookResult(y, total, total / size, tuple(alloc))
        cum = math.fsum([cum, tier_amt])
    raise UndersubscribedError(f"total demand {cum:,.2f} is below issue size {size:,.2f}")


def par_coupon(bond: Bond, settle: date, cutoff_yield: float) -> float:
    """Coupon rate that makes the bond price at par (clean = face) at the cutoff yield."""
    f = lambda c: price_from_yield(replace(bond, coupon_rate=c), settle, cutoff_yield) - bond.face
    lo, hi = 0.0, 1.0
    if f(lo) > 0 or f(hi) < 0:
        raise ValueError("no coupon in [0%, 100%] prices at par for this cutoff yield")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def demand_curve(bids: Sequence[Bid], bond: Bond, settle: date) -> List[Tuple[float, float]]:
    """[(price, quantity demanded at that price)] ascending in price; quantity is decreasing."""
    by_price = {}
    for b in bids:
        p = price_from_yield(bond, settle, b.yield_)
        by_price[p] = by_price.get(p, 0.0) + b.amount
    prices = sorted(by_price)
    out, running = [], 0.0
    for p in reversed(prices):          # highest price first: fewest buyers
        running += by_price[p]
        out.append((p, running))
    return sorted(out)


def book_elasticity(bids: Sequence[Bid], bond: Bond, settle: date) -> DemandFit:
    pts = demand_curve(bids, bond, settle)
    return demand_elasticity([p for p, _ in pts], [q for _, q in pts])
