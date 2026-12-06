"""
Phase 3.2 - City rules and profit (deterministic tools).

Two rules from City Ordinance 2026-14 (class baseline):
  1. FLEET CAP   : both firms together may deploy at most FLEET_CAP scooters (1,400).
  2. 15% DISCOUNT: an operator with MORE than DISCOUNT_THRESHOLD scooters (750) in
                   the whole city must give a 15% discount on every ride, in every zone.

Main functions:
  * apply_fleet_cap      - cuts fleets when the cap is exceeded (rule is configurable)
  * regulated_outcome    - prices and profits per zone AFTER both rules
  * best_allocation      - VeloGrid's most profitable split of a limited fleet across zones

Run from the project root:  uv run python -m velogrid.rules
"""
import pandas as pd

from velogrid.config import (B_ZONE, C1, C2, DISCOUNT_THRESHOLD, FLEET_CAP,
                             SOCIAL_DISCOUNT, ZONES)
from velogrid.market import city_equilibrium


# ---------------------------------------------------------------------------
# Rule 1: fleet cap
# ---------------------------------------------------------------------------
def apply_fleet_cap(q1_by_zone: dict, q2_by_zone: dict, cap: float = FLEET_CAP,
                    rule: str = "proportional") -> tuple[dict, dict, bool]:
    """
    If VeloGrid + MetroMove exceed the cap, cut the fleets.
      rule = "proportional"  : both firms are cut by the same percentage (our default)
      rule = "entrant_only"  : only VeloGrid is cut (the class rule, kept for comparison;
                               it produced the misleading '277 scooters' result, AI Log F9)
    Returns (new q1, new q2, cap_was_binding).
    """
    total1, total2 = sum(q1_by_zone.values()), sum(q2_by_zone.values())
    if total1 + total2 <= cap:
        return dict(q1_by_zone), dict(q2_by_zone), False

    if rule == "proportional":
        f = cap / (total1 + total2)
        return ({z: q * f for z, q in q1_by_zone.items()},
                {z: q * f for z, q in q2_by_zone.items()}, True)
    if rule == "entrant_only":
        f = max(0.0, cap - total2) / total1 if total1 > 0 else 0.0
        return {z: q * f for z, q in q1_by_zone.items()}, dict(q2_by_zone), True
    raise ValueError(f"Unknown cap rule: {rule}")


# ---------------------------------------------------------------------------
# Rule 2: discount + profit, zone by zone
# ---------------------------------------------------------------------------
def discount_applies(total_fleet: float, threshold: float = DISCOUNT_THRESHOLD) -> bool:
    """The ordinance says 'MORE than 750': exactly 750 is allowed without discount."""
    return total_fleet > threshold + 1e-9


def regulated_outcome(q1_by_zone: dict, q2_by_zone: dict, zones: dict = ZONES,
                      b: float = B_ZONE, c1: float = C1, c2: float = C2,
                      cap: float = FLEET_CAP, cap_rule: str = "proportional",
                      threshold: float = DISCOUNT_THRESHOLD,
                      discount: float = SOCIAL_DISCOUNT) -> tuple[pd.DataFrame, dict]:
    """
    What actually happens in the city for a given allocation of scooters:
      1. apply the fleet cap;
      2. market price in each zone:  P_v = a_v - b * (q1_v + q2_v);
      3. a firm above the threshold receives only 85% of that price, in every zone;
      4. profit = (price received - marginal cost) * scooters.
    Returns a per-zone table and a city summary.
    """
    q1, q2, cap_binding = apply_fleet_cap(q1_by_zone, q2_by_zone, cap, cap_rule)
    disc1 = discount_applies(sum(q1.values()), threshold)
    disc2 = discount_applies(sum(q2.values()), threshold)
    f1 = 1 - discount if disc1 else 1.0
    f2 = 1 - discount if disc2 else 1.0

    rows = []
    for name, (_, a, priority, _, _) in zones.items():
        x1, x2 = q1.get(name, 0.0), q2.get(name, 0.0)
        price = max(0.0, a - b * (x1 + x2))
        rows.append({
            "zone": name, "priority": priority,
            "q1": round(x1, 2), "q2": round(x2, 2),
            "market_price": round(price, 2),
            "price1": round(price * f1, 2), "price2": round(price * f2, 2),
            "profit1": round((price * f1 - c1) * x1, 2),
            "profit2": round((price * f2 - c2) * x2, 2),
        })
    df = pd.DataFrame(rows)
    summary = {
        "fleet1": round(sum(q1.values()), 2), "fleet2": round(sum(q2.values()), 2),
        "cap_binding": cap_binding, "cap_rule": cap_rule,
        "discount1": disc1, "discount2": disc2,
        "profit1": round(df["profit1"].sum(), 2), "profit2": round(df["profit2"].sum(), 2),
    }
    return df, summary


# ---------------------------------------------------------------------------
# VeloGrid's best split of a limited fleet
# ---------------------------------------------------------------------------
def best_allocation(q2_by_zone: dict, max_fleet: float = DISCOUNT_THRESHOLD,
                    zones: dict = ZONES, b: float = B_ZONE, c: float = C1) -> dict:
    """
    VeloGrid's profit-maximising scooters per zone when its TOTAL fleet may not
    exceed max_fleet (e.g. 750 to avoid the discount), given MetroMove's fleet.

    Maths (Lagrange multiplier): in every zone,
        q_v = max(0, (a_v - c - b*q2_v - lam) / (2b))
    where lam >= 0 is the 'shadow price' of one extra scooter. If the unconstrained
    best responses already fit, lam = 0. Otherwise lam is found by bisection so that
    the fleets add up exactly to max_fleet.
    """
    def alloc(lam: float) -> dict:
        return {z: max(0.0, (a - c - b * q2_by_zone.get(z, 0.0) - lam) / (2 * b))
                for z, (_, a, _, _, _) in zones.items()}

    if sum(alloc(0.0).values()) <= max_fleet:
        return alloc(0.0)
    lo, hi = 0.0, max(a for _, a, _, _, _ in zones.values())
    for _ in range(100):
        mid = (lo + hi) / 2
        if sum(alloc(mid).values()) > max_fleet:
            lo = mid
        else:
            hi = mid
    return alloc(hi)


# ---------------------------------------------------------------------------
# Demonstration: the class trap and the shock, now zone by zone
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pd.set_option("display.width", 140)
    eq = city_equilibrium().set_index("zone")
    q1_nash, q2_nash = eq["q1"].to_dict(), eq["q2"].to_dict()

    print("=== A. The 750 trap, zone by zone (MetroMove at its equilibrium) ===")
    _, s_nash = regulated_outcome(q1_nash, q2_nash)
    q1_best = best_allocation(q2_nash, 750)
    df_best, s_best = regulated_outcome(q1_best, q2_nash)
    print(f"Nash (no rules):  fleet {s_nash['fleet1']}, discount {s_nash['discount1']}, "
          f"profit {s_nash['profit1']:,.2f} EUR")
    print(f"Best split @750:  fleet {s_best['fleet1']}, discount {s_best['discount1']}, "
          f"profit {s_best['profit1']:,.2f} EUR")
    cut = pd.DataFrame({"nash_q1": q1_nash, "best_q1": q1_best})
    cut["cut"] = cut["nash_q1"] - cut["best_q1"]
    cut["cut_%"] = 100 * cut["cut"] / cut["nash_q1"]
    print("\nWhere VeloGrid removes scooters to stay at 750:")
    print(cut.round(2).to_string())

    print("\n=== B. The shock: MetroMove cost 22 EUR, cap 1,150 ===")
    eq_s = city_equilibrium(c2=22).set_index("zone")
    for rule in ["entrant_only", "proportional"]:
        _, s = regulated_outcome(eq_s["q1"].to_dict(), eq_s["q2"].to_dict(),
                                 c2=22, cap=1150, cap_rule=rule)
        print(f"{rule:13}: VeloGrid {s['fleet1']:7.2f} scooters, profit {s['profit1']:>10,.2f} | "
              f"MetroMove {s['fleet2']:7.2f} scooters, profit {s['profit2']:>10,.2f} | "
              f"discount MetroMove: {s['discount2']}")

    # Sanity checks
    assert s_nash["discount1"] and not s_best["discount1"]
    assert abs(s_best["fleet1"] - 750) < 0.01
    assert s_best["profit1"] > s_nash["profit1"]
    assert not discount_applies(750) and discount_applies(751)
    print("\nChecks passed.")