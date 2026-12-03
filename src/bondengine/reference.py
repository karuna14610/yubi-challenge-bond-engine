"""Independent arbitrary-precision (Decimal) oracle used to prove numerical parity."""
from __future__ import annotations
from datetime import date
from decimal import Decimal, getcontext

from .bond import Bond

getcontext().prec = 60


def dirty_price_decimal(bond: Bond, settle: date, ytm: str | float) -> Decimal:
    w, amounts, _ = bond.pricing_inputs(settle)
    f = Decimal(bond.frequency)
    v = Decimal(1) + Decimal(str(ytm)) / f
    total = Decimal(0)
    for j, a in enumerate(amounts):
        total += Decimal(repr(a)) * (v ** (-(Decimal(repr(w)) + j)))
    return total


def clean_price_decimal(bond: Bond, settle: date, ytm) -> Decimal:
    return dirty_price_decimal(bond, settle, ytm) - Decimal(repr(bond.accrued_interest(settle)))
