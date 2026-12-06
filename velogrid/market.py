"""
Phase 3.1 - The Cournot market, zone by zone.

In the class model there was ONE market:  P = a - b * (q1 + q2).
Now every zone v has its own market:       P_v = a_v - b * (q1_v + q2_v)
  * a_v : demand intercept of zone v (from config.ZONES)
  * b   : demand slope per zone (config.B_ZONE = 0.5)
  * q1_v, q2_v : scooters that VeloGrid (1) and MetroMove (2) put in zone v
Firms pay the same marginal cost in every zone (c1 = 35, c2 = 45 EUR).

Because the zones are independent markets, the Cournot equilibrium of the city
is simply the equilibrium of each zone, computed separately.

All functions here are plain maths (no LLM). Later they are wrapped as tools.
Run from the project root:  uv run python -m velogrid.market
"""
import pandas as pd

from velogrid.config import B_ZONE, C1, C2, ZONES


# ---------------------------------------------------------------------------
# One zone
# ---------------------------------------------------------------------------
def best_response(q_rival: float, a: float, b: float = B_ZONE, c: float = C1) -> float:
    """
    Profit-maximising quantity for a firm in one zone, given the rival's quantity.
    From maximising (a - b*(q + q_rival) - c) * q  ->  q = (a - c - b*q_rival) / (2b).
    Never negative: if the zone is not profitable, the answer is 0.
    """
    return max(0.0, (a - c - b * q_rival) / (2 * b))


def zone_cournot(a: float, b: float = B_ZONE, c1: float = C1, c2: float = C2) -> dict:
    """
    Cournot-Nash equilibrium of one zone (both firms play their best response).
      q1* = (a - 2*c1 + c2) / (3b)      q2* = (a - 2*c2 + c1) / (3b)
    Same formula as the class tool, applied to one zone.
    """
    q1 = max(0.0, (a - 2 * c1 + c2) / (3 * b))
    q2 = max(0.0, (a - 2 * c2 + c1) / (3 * b))
    price = max(0.0, a - b * (q1 + q2))
    return {
        "q1": q1,
        "q2": q2,
        "price": price,
        "profit1": (price - c1) * q1,
        "profit2": (price - c2) * q2,
        "margin1": price - c1,          # profit per VeloGrid scooter in this zone
    }


# ---------------------------------------------------------------------------
# The whole city
# ---------------------------------------------------------------------------
def city_equilibrium(zones: dict = ZONES, b: float = B_ZONE,
                     c1: float = C1, c2: float = C2) -> pd.DataFrame:
    """Unconstrained Cournot equilibrium in every zone (one row per zone)."""
    rows = []
    for name, (_, a, priority, _, _) in zones.items():
        eq = zone_cournot(a, b, c1, c2)
        rows.append({"zone": name, "demand_a": a, "priority": priority,
                     **{k: round(v, 2) for k, v in eq.items()}})
    return pd.DataFrame(rows)


def market_outcome(q1_by_zone: dict, q2_by_zone: dict, zones: dict = ZONES,
                   b: float = B_ZONE, c1: float = C1, c2: float = C2) -> pd.DataFrame:
    """
    Prices and profits for ANY allocation of scooters, not only the equilibrium.
    This is what the simulation uses every round: firms choose how many scooters
    to put in each zone, and the market sets the price in each zone.
    (City rules - fleet cap and 15% discount - are added in Phase 3.2.)
    """
    rows = []
    for name, (_, a, priority, _, _) in zones.items():
        q1, q2 = q1_by_zone.get(name, 0.0), q2_by_zone.get(name, 0.0)
        price = max(0.0, a - b * (q1 + q2))
        rows.append({"zone": name, "priority": priority, "q1": q1, "q2": q2,
                     "price": round(price, 2),
                     "profit1": round((price - c1) * q1, 2),
                     "profit2": round((price - c2) * q2, 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Check against the class result
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pd.set_option("display.width", 140)
    eq = city_equilibrium()
    print("=== Unconstrained Cournot equilibrium, zone by zone ===")
    print(eq.to_string(index=False))

    tot1, tot2 = eq["q1"].sum(), eq["q2"].sum()
    print(f"\nCity totals: VeloGrid {tot1:.2f} scooters, MetroMove {tot2:.2f} scooters")
    print(f"VeloGrid profit {eq['profit1'].sum():,.2f} EUR/month, "
          f"MetroMove profit {eq['profit2'].sum():,.2f} EUR/month")

    # Sanity checks
    assert abs(tot1 - 766.67) < 0.1, "VeloGrid total should match the class (766.67)"
    assert abs(tot2 - 566.67) < 0.1, "MetroMove total should match the class (566.67)"
    q2 = eq.set_index("zone").loc["Trindade", "q2"]
    assert abs(best_response(q2, 175) - eq.set_index("zone").loc["Trindade", "q1"]) < 0.01, \
        "In equilibrium, each firm's quantity must be its best response"
    print("\nChecks passed: totals match the class model and equilibrium = mutual best responses.")