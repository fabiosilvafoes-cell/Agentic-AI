"""Phase 3 - Cournot market and city rules (deterministic tools)."""
import pytest

from velogrid.config import B_ZONE, C1, C2, FLEET_CAP, ZONES
from velogrid.market import best_response, city_equilibrium, zone_cournot
from velogrid.rules import apply_fleet_cap, best_allocation, discount_applies, regulated_outcome


def test_zone_cournot_is_a_mutual_best_response():
    eq = zone_cournot(150)
    assert best_response(eq["q2"], 150, c=C1) == pytest.approx(eq["q1"])
    assert best_response(eq["q1"], 150, c=C2) == pytest.approx(eq["q2"])
    assert eq["price"] == pytest.approx(150 - B_ZONE * (eq["q1"] + eq["q2"]))


def test_city_totals_match_the_class_baseline():
    eq = city_equilibrium()
    assert eq["q1"].sum() == pytest.approx(766.67, abs=0.1)
    assert eq["q2"].sum() == pytest.approx(566.67, abs=0.1)


def test_margin_is_highest_in_the_centre():
    eq = city_equilibrium().set_index("zone")
    assert eq.loc["Trindade", "margin1"] == pytest.approx(50.0)
    assert eq.loc["Rio Tinto", "margin1"] == pytest.approx(26.67, abs=0.01)


def test_discount_is_strictly_above_750():
    assert not discount_applies(750)
    assert discount_applies(750.01)


def test_cap_not_binding_below_cap():
    q1, q2 = {"Trindade": 500}, {"Trindade": 400}
    n1, n2, binding = apply_fleet_cap(q1, q2, cap=FLEET_CAP)
    assert not binding and n1 == q1 and n2 == q2


def test_proportional_cap_cuts_both_by_same_share():
    n1, n2, binding = apply_fleet_cap({"A": 800}, {"A": 600}, cap=1150, rule="proportional")
    assert binding
    assert n1["A"] + n2["A"] == pytest.approx(1150)
    assert n1["A"] / 800 == pytest.approx(n2["A"] / 600)


def test_entrant_only_cap_cuts_only_velogrid():
    n1, n2, _ = apply_fleet_cap({"A": 800}, {"A": 600}, cap=1150, rule="entrant_only")
    assert n2["A"] == 600 and n1["A"] == pytest.approx(550)


def test_regulated_outcome_applies_15pct_discount_above_750():
    q1 = {z: v for z, v in city_equilibrium().set_index("zone")["q1"].items()}   # 766.67 > 750
    q2 = {z: v for z, v in city_equilibrium().set_index("zone")["q2"].items()}
    df, s = regulated_outcome(q1, q2)
    assert s["discount1"] and not s["discount2"]
    row = df.iloc[0]
    assert row["price1"] == pytest.approx(0.85 * row["market_price"], abs=0.01)


def test_best_allocation_uses_750_and_beats_nash_with_discount():
    q2 = {z: v for z, v in city_equilibrium().set_index("zone")["q2"].items()}
    plan = best_allocation(q2, 750)
    assert sum(plan.values()) == pytest.approx(750, abs=0.01)
    _, best = regulated_outcome(plan, q2)
    q1_nash = {z: v for z, v in city_equilibrium().set_index("zone")["q1"].items()}
    _, nash = regulated_outcome(q1_nash, q2)
    assert best["profit1"] == pytest.approx(30597.05, abs=1.0)
    assert best["profit1"] > nash["profit1"]