"""Seeded synthetic term-sheet and market-data generator (deterministic)."""
from __future__ import annotations
import random
from datetime import date, timedelta
from typing import List, Tuple

from .bond import Bond
from .daycount import DayCount
from .schedule import BusinessDayConvention


def make_bonds(n: int, seed: int = 7, settle: date = date(2025, 6, 2)) -> Tuple[List[Bond], List[float]]:
    rng = random.Random(seed)
    dcs = list(DayCount)
    bdcs = list(BusinessDayConvention)
    bonds, ytms = [], []
    for i in range(n):
        issue = settle - timedelta(days=rng.randint(1, 365 * 6))
        tenor_days = rng.randint(400, 365 * 30)
        bonds.append(Bond(
            bond_id=f"SYN{i:07d}",
            coupon_rate=round(rng.uniform(0.0, 0.12), 4),
            frequency=rng.choice([1, 2, 4, 12]),
            issue_date=issue,
            maturity_date=settle + timedelta(days=tenor_days),
            day_count=rng.choice(dcs),
            bdc=rng.choice(bdcs),
            eom=rng.random() < 0.3,
            redemption=rng.choice([100.0, 100.0, 100.0, 102.5]),
        ))
        ytms.append(round(rng.uniform(0.01, 0.15), 5))
    return bonds, ytms
