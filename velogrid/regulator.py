"""
Phase 3.3 - The Regulator's tools and the SDG equity indicator (deterministic).

  * residents_by_zone      - how many of the 500 commuters live in each zone
  * hhi_by_zone            - market concentration per zone (Herfindahl-Hirschman Index)
  * predatory_pricing      - a firm selling below its cost at a high-centrality hub
  * paer                   - Peripheral Access Equity Ratio (our SDG 10/11 indicator)
  * equity_rebalance       - the guardrail: minimum move of scooters that brings PAER
                             back to the threshold, and what it costs in profit

Run from the project root:  uv run python -m velogrid.regulator
"""
import networkx as nx
import pandas as pd

from velogrid.config import (C1, C2, CENTRAL_ZONES, HHI_DOMINANCE, HUB_BETWEENNESS,
                             N_COMMUTERS, PAER_DEFAULT, PRIORITY_ZONES, ZONES)
from velogrid.rules import regulated_outcome


# ---------------------------------------------------------------------------
# Residents
# ---------------------------------------------------------------------------
def residents_by_zone(n: int = N_COMMUTERS, zones: dict = ZONES) -> dict:
    """Commuters living in each zone, proportional to demand (they add up to n)."""
    total_a = sum(a for _, a, _, _, _ in zones.values())
    raw = {z: n * a / total_a for z, (_, a, _, _, _) in zones.items()}
    res = {z: int(r) for z, r in raw.items()}
    # give the leftover residents to the zones with the largest remainders
    for z in sorted(raw, key=lambda z: raw[z] - res[z], reverse=True)[: n - sum(res.values())]:
        res[z] += 1
    return res


# ---------------------------------------------------------------------------
# Market concentration
# ---------------------------------------------------------------------------
def hhi_by_zone(q1_by_zone: dict, q2_by_zone: dict,
                dominance: float = HHI_DOMINANCE) -> pd.DataFrame:
    """
    HHI = sum of squared market shares (in %), from 0 to 10,000.
    With only two firms the HHI is at least 5,000 (a 50/50 split) and 10,000 is a
    monopoly, so we flag DOMINANCE when one firm holds more than 75% of a zone
    (HHI > 6,250), instead of using general competition thresholds.
    """
    rows = []
    for z in q1_by_zone:
        q1, q2 = q1_by_zone[z], q2_by_zone.get(z, 0.0)
        total = q1 + q2
        s1 = 100 * q1 / total if total > 0 else 0.0
        s2 = 100 * q2 / total if total > 0 else 0.0
        hhi = s1 ** 2 + s2 ** 2
        rows.append({"zone": z, "share1_%": round(s1, 1), "share2_%": round(s2, 1),
                     "hhi": round(hhi), "dominance": hhi > dominance,
                     "no_service": total == 0})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Predatory pricing at transfer hubs
# ---------------------------------------------------------------------------
def predatory_pricing(outcome_df: pd.DataFrame, G: nx.Graph,
                      hub_threshold: float = HUB_BETWEENNESS,
                      c1: float = C1, c2: float = C2) -> pd.DataFrame:
    """
    Flags a firm that sells BELOW ITS OWN COST in a high-centrality hub
    (betweenness >= hub_threshold). Selling at a loss where most trips pass through
    is the classic way to push a rival out (price below cost = predatory test).
    outcome_df comes from rules.regulated_outcome (columns price1, price2, q1, q2).
    """
    btw = nx.betweenness_centrality(G, weight="travel_min", normalized=True)
    rows = []
    for _, r in outcome_df.iterrows():
        hub = btw[r["zone"]] >= hub_threshold
        rows.append({"zone": r["zone"], "betweenness": round(btw[r["zone"]], 3), "hub": hub,
                     "predatory1": hub and r["q1"] > 0 and r["price1"] < c1,
                     "predatory2": hub and r["q2"] > 0 and r["price2"] < c2})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# SDG indicator: PAER
# ---------------------------------------------------------------------------
def paer(q_by_zone: dict, residents: dict | None = None,
         priority: list = PRIORITY_ZONES, central: list = CENTRAL_ZONES) -> float:
    """
    Peripheral Access Equity Ratio =
        average scooters per resident in priority zones
        ---------------------------------------------------
        average scooters per resident in central zones
    1.0 = equal access; 0.5 = priority zones have half the access of the centre.
    Divided by RESIDENTS, never by active users: otherwise the ratio would improve
    when people in poor zones give up using scooters.
    For VeloGrid's PAER pass q1; for the market PAER pass q1 + q2.
    """
    residents = residents or residents_by_zone()
    per_res = {z: q_by_zone.get(z, 0.0) / residents[z] for z in residents}
    num = sum(per_res[z] for z in priority) / len(priority)
    den = sum(per_res[z] for z in central) / len(central)
    return num / den if den > 0 else 0.0


# ---------------------------------------------------------------------------
# Guardrail: equity rebalancing
# ---------------------------------------------------------------------------
def equity_rebalance(q1_by_zone: dict, q2_by_zone: dict,
                     threshold: float = PAER_DEFAULT, step: float = 0.5,
                     residents: dict | None = None) -> dict:
    """
    If VeloGrid's PAER is below the threshold, move scooters - one small step at a
    time - from the best-served central zone to the worst-served priority zone,
    until PAER reaches the threshold. The total fleet does not change (so the 750
    limit is still respected). Returns the new plan and the cost of equity.
    """
    residents = residents or residents_by_zone()
    before = paer(q1_by_zone, residents)
    q = dict(q1_by_zone)
    moved = 0.0
    while paer(q, residents) < threshold:
        donor = max(CENTRAL_ZONES, key=lambda z: q[z] / residents[z])
        receiver = min(PRIORITY_ZONES, key=lambda z: q[z] / residents[z])
        if q[donor] < step:
            break  # nothing left to move
        q[donor] -= step
        q[receiver] += step
        moved += step

    _, s_before = regulated_outcome(q1_by_zone, q2_by_zone)
    _, s_after = regulated_outcome(q, q2_by_zone)
    return {
        "triggered": moved > 0,
        "paer_before": round(before, 3),
        "paer_after": round(paer(q, residents), 3),
        "threshold": threshold,
        "scooters_moved": moved,
        "profit_before": s_before["profit1"],
        "profit_after": s_after["profit1"],
        "equity_cost_eur": round(s_before["profit1"] - s_after["profit1"], 2),
        "new_plan": q,
    }


# ---------------------------------------------------------------------------
# Demonstration
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from velogrid.market import city_equilibrium
    from velogrid.network import build_networks
    from velogrid.rules import best_allocation

    pd.set_option("display.width", 140)
    eq = city_equilibrium().set_index("zone")
    q2 = eq["q2"].to_dict()
    q1 = best_allocation(q2, 750)               # VeloGrid's profit-best plan at 750
    res = residents_by_zone()
    print("Residents per zone:", res, "| total", sum(res.values()))

    print("\n=== 1. HHI per zone (profit-best plan at 750) ===")
    print(hhi_by_zone(q1, q2).to_string(index=False))

    print("\n=== 2. Predatory pricing check at hubs (small-world network) ===")
    out, _ = regulated_outcome(q1, q2)
    print(predatory_pricing(out, build_networks()["small_world"]).to_string(index=False))

    print("\n=== 3. PAER ===")
    market = {z: q1[z] + q2[z] for z in q1}
    print(f"VeloGrid PAER: {paer(q1):.3f} | Market PAER: {paer(market):.3f}")

    print("\n=== 4. Guardrail at each threshold (profit-best plan) ===")
    for t in [0.80, 0.90, 0.95]:
        r = equity_rebalance(q1, q2, threshold=t)
        print(f"threshold {t:.2f}: triggered {str(r['triggered']):5} | PAER {r['paer_before']} -> "
              f"{r['paer_after']} | moved {r['scooters_moved']:5.1f} scooters | "
              f"cost of equity {r['equity_cost_eur']:8.2f} EUR/month")

    print("\n=== 5. A greedy plan: VeloGrid moves 30 scooters from priority zones to Trindade ===")
    greedy = dict(q1)
    for z in PRIORITY_ZONES:
        greedy[z] -= 10
    greedy["Trindade"] += 30
    r = equity_rebalance(greedy, q2, threshold=0.90)
    print(f"PAER {r['paer_before']} -> {r['paer_after']} after moving {r['scooters_moved']} scooters; "
          f"cost of equity {r['equity_cost_eur']} EUR/month")
    print(hhi_by_zone(greedy, q2).set_index("zone").loc[["Trindade", "Rio Tinto"]].to_string())

    # Sanity checks
    assert sum(res.values()) == 500
    assert abs(sum(r["new_plan"].values()) - sum(greedy.values())) < 1e-9, "fleet must not change"
    assert r["paer_after"] >= 0.90
    assert hhi_by_zone({"x": 10}, {"x": 10})["hhi"][0] == 5000
    print("\nChecks passed.")