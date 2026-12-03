import math
import numpy as np
import pytest
from datetime import date
from bondengine import Bond, DiscountCurve, clean_price_curve, solve_z_spread
from bondengine.curve import dirty_price_curve
from bondengine.elasticity import demand_elasticity, revenue_optimal_direction

S = date(2025, 6, 2)
B = Bond("C", 0.07, 2, date(2020, 6, 15), date(2032, 6, 15))


def test_flat_curve_discount_factors_and_interpolation():
    c = DiscountCurve(S, [1, 5, 10], [0.05, 0.05, 0.05])
    for t in (0.2, 1, 3.3, 10, 25):
        assert c.df(t) == pytest.approx(math.exp(-0.05 * t), rel=1e-14)
    assert c.df(0) == 1.0


def test_curve_monotone_df_for_positive_rates():
    c = DiscountCurve(S, [0.5, 2, 10], [0.03, 0.05, 0.06])
    ts = np.linspace(0.01, 30, 300)
    d = [c.df(t) for t in ts]
    assert all(a > b for a, b in zip(d, d[1:]))


def test_curve_validation():
    with pytest.raises(ValueError): DiscountCurve(S, [2, 1], [0.1, 0.1])
    with pytest.raises(ValueError): DiscountCurve(S, [1], [])


def test_z_spread_roundtrip_and_monotonic():
    c = DiscountCurve(S, [0.5, 1, 2, 5, 10], [0.05, 0.052, 0.055, 0.06, 0.065])
    for s in (-0.005, 0.0, 0.01, 0.045):
        px = clean_price_curve(B, S, c, s)
        assert solve_z_spread(B, S, c, px) == pytest.approx(s, abs=1e-9)
    assert clean_price_curve(B, S, c, 0.02) < clean_price_curve(B, S, c, 0.01)


def test_z_spread_out_of_range_raises():
    c = DiscountCurve(S, [1, 10], [0.05, 0.06])
    with pytest.raises(ValueError): solve_z_spread(B, S, c, 1.0)


def test_demand_elasticity_recovers_true_exponent():
    rng = np.random.default_rng(0)
    p = rng.uniform(90, 110, 500)
    q = 5e5 * p ** -2.2
    f = demand_elasticity(p, q)
    assert f.elasticity == pytest.approx(-2.2, abs=1e-9) and f.r2 == pytest.approx(1.0)
    assert revenue_optimal_direction(f.elasticity) == "lower price"
    assert revenue_optimal_direction(-0.4) == "raise price"


def test_demand_elasticity_rejects_bad_data():
    with pytest.raises(ValueError): demand_elasticity([1, 2], [1, 2])
    with pytest.raises(ValueError): demand_elasticity([1, 2, 3], [1, 0, 3])
    with pytest.raises(ValueError): demand_elasticity([5, 5, 5], [1, 2, 3])


def test_cli_price_and_yield_roundtrip(capsys):
    import json
    from pathlib import Path
    from bondengine.cli import main
    ts = str(Path(__file__).resolve().parents[1] / "data" / "sample_bond.json")
    main([ts, "--settle", "2025-06-02", "--ytm", "0.069"])
    q = json.loads(capsys.readouterr().out)
    main([ts, "--settle", "2025-06-02", "--price", str(q["clean"])])
    q2 = json.loads(capsys.readouterr().out)
    assert q2["ytm"] == pytest.approx(0.069, abs=1e-10)
