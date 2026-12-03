"""CLI:  python -m bondengine.cli data/sample_bond.json --settle 2025-06-02 (--ytm 0.069 | --price 102.5)"""
from __future__ import annotations
import argparse, json
from datetime import date
from .bond import Bond
from .daycount import DayCount
from .schedule import BusinessDayConvention
from .pricing import quote, yield_from_price, risk_measures, price_from_yield


def load_bond(path: str) -> Bond:
    d = json.load(open(path))
    return Bond(d["bond_id"], float(d["coupon_rate"]), int(d["frequency"]),
                date.fromisoformat(d["issue_date"]), date.fromisoformat(d["maturity_date"]),
                DayCount(d.get("day_count", "30/360 US")),
                BusinessDayConvention(d.get("bdc", "none")), bool(d.get("eom", False)),
                float(d.get("face", 100.0)), float(d.get("redemption", 100.0)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("termsheet")
    ap.add_argument("--settle", required=True, type=date.fromisoformat)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ytm", type=float)
    g.add_argument("--price", type=float, help="clean price")
    a = ap.parse_args(argv)
    b = load_bond(a.termsheet)
    y = a.ytm if a.ytm is not None else yield_from_price(b, a.settle, a.price)
    out = {"bond": b.bond_id, "settle": a.settle.isoformat(), **quote(b, a.settle, y).__dict__,
           **risk_measures(b, a.settle, y)}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
