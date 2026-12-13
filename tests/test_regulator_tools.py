"""Phase 3.3 - Regulator tools and the SDG indicator (PAER)."""
import pytest

from velogrid.config import CENTRAL_ZONES, PRIORITY_ZONES, ZONES
from velogrid.market import city_equilibrium
from velogrid.network import build_radial
from velogrid.regulator import equity_rebalance, hhi_by_zone, paer, predatory_pricing, residents_by_zone
from velogrid.rules import best_allocation, regulated_outcome


def eq():
    e = city_equilibrium().set_index("zone")
    return e["q1"].to_dict(), e["q2"].to_dict()


def test_residents_sum_to_500():
    r = residents_by_zone()
    assert sum(r.values()) == 500 and set(r) == set(ZONES)


def test_hhi_formula_and_dominance_flag():
    df = hhi_by_zone({"A": 50, "B": 80}, {"A": 50, "B": 20}).set_index("zone")
    assert df.loc["A", "hhi"] == 5000 and not df.loc["A", "dominance"]
    assert df.loc["B", "hhi"] == 6800 and df.loc["B", "dominance"]


def test_no_dominance_in_equilibrium():
    q1, q2 = eq()
    assert not hhi_by_zone(q1, q2)["dominance"].any()


def test_paer_equal_access_is_one():
    r = residents_by_zone()
    q = {z: 0.2 * r[z] for z in r}
    assert paer(q, r) == pytest.approx(1.0)


def test_paer_of_velogrid_best_split_is_0_924():
    q1, q2 = eq()
    assert paer(best_allocation(q2, 750)) == pytest.approx(0.924, abs=0.001)


def test_equity_rebalance_reaches_threshold_and_keeps_fleet():
    q1, q2 = eq()
    plan = {z: (v * 0.5 if z in PRIORITY_ZONES else v) for z, v in best_allocation(q2, 750).items()}
    r = equity_rebalance(plan, q2, threshold=0.90)
    assert r["triggered"] and r["paer_before"] < 0.90 <= r["paer_after"] + 1e-6
    assert sum(r["new_plan"].values()) == pytest.approx(sum(plan.values()))
    for z in CENTRAL_ZONES:
        assert r["new_plan"][z] <= plan[z] + 1e-9


def test_equity_rebalance_does_nothing_above_threshold():
    q1, q2 = eq()
    r = equity_rebalance(best_allocation(q2, 750), q2, threshold=0.90)
    assert not r["triggered"] and r["scooters_moved"] == 0


def test_no_predatory_pricing_in_equilibrium():
    q1, q2 = eq()
    df, _ = regulated_outcome(q1, q2)
    pred = predatory_pricing(df, build_radial())
    assert not (pred["predatory1"] | pred["predatory2"]).any()