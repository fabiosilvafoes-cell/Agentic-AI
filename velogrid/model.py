"""
Phase 4 - The city simulation (Mesa).

VERSION 4.2: commuters + companies that decide every round with simple rules.
Order of one round:
  1. FIRMS DECIDE  - MetroMove and VeloGrid choose scooters per zone, using last
                     round's rival fleet and the current zone demand a_v,t
  2. MARKET        - prices and profits per zone after the city rules (cap, discount)
  3. COMMUTERS     - everyone rides (experience), then reacts to friends (decide)
  4. DEMAND UPDATE - a_v,t+1 = a_v x (share of residents who still ride)
  5. RECORD        - one row per zone and one row for the city

The full round loop with data collection and experiment settings is finished in 4.3.
Run from the project root:  uv run python -m velogrid.model
"""
import math

import pandas as pd
from mesa import Model

from velogrid.commuters import (METROMOVE, OPERATORS, VELOGRID, Commuter,
                                build_social_network)
from velogrid.config import (PRICE_TOL_RANGE, PRICE_TOL_RANGE_PRIORITY, SEED,
                             TOLERANCE_RANGE, WAIT_BASE_MIN, ZONES)
from velogrid.firms import MetroMoveRules, VeloGridRules
from velogrid.market import city_equilibrium
from velogrid.regulator import paer, residents_by_zone
from velogrid.rules import best_allocation, regulated_outcome


class CityModel(Model):
    def __init__(self, seed: int = SEED, velogrid_cls=VeloGridRules,
                 q1_start: dict | None = None):
        super().__init__(rng=seed)
        self.residents = residents_by_zone()
        self.active_share = {z: 1.0 for z in ZONES}   # share of residents riding

        # Starting fleets: MetroMove at its equilibrium, VeloGrid at its best 750 split
        eq = city_equilibrium().set_index("zone")
        q2_start = eq["q2"].to_dict()
        q1_start = q1_start or best_allocation(q2_start, 750)
        self.velogrid = velogrid_cls(self, q1_start)
        self.metromove = MetroMoveRules(self, q2_start)

        # Commuters and their friendship network
        eq_price = eq["price"].to_dict()
        for zone, n in self.residents.items():
            low, high = PRICE_TOL_RANGE_PRIORITY if ZONES[zone][2] else PRICE_TOL_RANGE
            for _ in range(n):
                Commuter(self, zone, tolerance=self.random.uniform(*TOLERANCE_RANGE),
                         max_price=eq_price[zone] * self.random.uniform(low, high))
        self.commuters = list(self.agents_by_type[Commuter])
        self.social_network = build_social_network(self.commuters, seed=seed)
        for c in self.commuters:
            q1, q2 = self.fleet(c.zone, VELOGRID), self.fleet(c.zone, METROMOVE)
            if q1 + q2 > 0:
                c.operator = VELOGRID if self.random.random() < q1 / (q1 + q2) else METROMOVE

        self.zone_history: list[dict] = []
        self.city_history: list[dict] = []

    # ---- what agents can see ------------------------------------------------
    def zones_now(self) -> dict:
        """Zones with their CURRENT demand: a_v,t = a_v x share of residents riding."""
        return {z: (t, a * self.active_share[z], p, lat, lon)
                for z, (t, a, p, lat, lon) in ZONES.items()}

    def firm(self, op: str):
        return self.velogrid if op == VELOGRID else self.metromove

    def fleet(self, zone: str, op: str) -> float:
        return self.firm(op).fleet.get(zone, 0.0)

    def service(self, zone: str, op: str) -> tuple[float, float]:
        """(expected wait in minutes, price paid) for a rider of `op` in `zone`."""
        fleet = self.fleet(zone, op)
        if fleet <= 0:
            return math.inf, self.prices[op][zone]
        riders = max(1, self.riders[op][zone])
        return WAIT_BASE_MIN * riders / fleet, self.prices[op][zone]

    # ---- one round ----------------------------------------------------------
    def step(self) -> None:
        # 1. firms decide (both use last round's information)
        if self.steps > 1:
            self.last_fleets = {VELOGRID: dict(self.velogrid.fleet),
                                METROMOVE: dict(self.metromove.fleet)}
            self.metromove.decide()
            self.velogrid.decide()

        # 2. market: prices and profits after the city rules
        df, summary = regulated_outcome(self.velogrid.fleet, self.metromove.fleet,
                                        zones=self.zones_now())
        df = df.set_index("zone")
        self.prices = {VELOGRID: df["price1"].to_dict(), METROMOVE: df["price2"].to_dict()}
        self.velogrid.profit, self.metromove.profit = summary["profit1"], summary["profit2"]
        self.riders = {op: {z: 0 for z in ZONES} for op in OPERATORS}
        for c in self.commuters:
            if c.operator:
                self.riders[c.operator][c.zone] += 1

        # 3. commuters ride, then react to their friends
        self.agents_by_type[Commuter].shuffle_do("experience")
        self.agents_by_type[Commuter].shuffle_do("decide")

        # 4. demand for next round follows how many residents still ride
        for z in ZONES:
            people = [c for c in self.commuters if c.zone == z]
            self.active_share[z] = sum(c.operator is not None for c in people) / len(people)

        # 5. record
        self._record(df, summary)

    def _record(self, df: pd.DataFrame, summary: dict) -> None:
        for z in ZONES:
            people = [c for c in self.commuters if c.zone == z]
            self.zone_history.append({
                "round": self.steps, "zone": z, "priority": ZONES[z][2],
                "demand_a": round(self.zones_now()[z][1], 2),
                "q1": round(self.velogrid.fleet[z], 2), "q2": round(self.metromove.fleet[z], 2),
                "price": df.loc[z, "market_price"],
                "riders_velogrid": sum(c.operator == VELOGRID for c in people),
                "riders_metromove": sum(c.operator == METROMOVE for c in people),
                "not_riding": sum(c.operator is None for c in people),
                "bad_rides": sum(c.bad for c in people),
                "switched": sum(c.last_action == "switch" for c in people),
                "dropped": sum(c.last_action == "drop" for c in people),
                "rejoined": sum(c.last_action == "rejoin" for c in people),
            })
        market = {z: self.velogrid.fleet[z] + self.metromove.fleet[z] for z in ZONES}
        self.city_history.append({
            "round": self.steps,
            "fleet_velogrid": summary["fleet1"], "fleet_metromove": summary["fleet2"],
            "profit_velogrid": summary["profit1"], "profit_metromove": summary["profit2"],
            "discount_velogrid": summary["discount1"], "cap_binding": summary["cap_binding"],
            "paer_velogrid": round(paer(self.velogrid.fleet, self.residents), 3),
            "paer_market": round(paer(market, self.residents), 3),
            "riding_%": round(100 * sum(c.operator is not None for c in self.commuters) / len(self.commuters), 1),
            "bad_rides": sum(c.bad for c in self.commuters),
            "switched": sum(c.last_action == "switch" for c in self.commuters),
        })

    def results(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return pd.DataFrame(self.city_history), pd.DataFrame(self.zone_history)


# ---------------------------------------------------------------------------
# Test: does the market stay stable? does a periphery cut create a vicious circle?
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from velogrid.config import PRIORITY_ZONES

    pd.set_option("display.width", 170)
    eq = city_equilibrium().set_index("zone")
    q1_best = best_allocation(eq["q2"].to_dict(), 750)

    # Scenario B starts from a periphery cut (half the fleet moved from priority zones
    # to the centre); after round 1 VeloGrid follows its normal profit rule.
    q1_cut = dict(q1_best)
    moved = sum(q1_cut[z] / 2 for z in PRIORITY_ZONES)
    for z in PRIORITY_ZONES:
        q1_cut[z] /= 2
    for z in ["Trindade", "Aliados", "Boavista"]:
        q1_cut[z] += moved / 3

    for name, start in [("A. Start from the balanced plan", None),
                        ("B. Start from a periphery cut, then profit rule", q1_cut)]:
        model = CityModel(q1_start=start)
        for _ in range(15):
            model.step()
        city, zones = model.results()
        print(f"\n=== {name} ===")
        print(city.to_string(index=False))
        last = zones[zones["round"] == zones["round"].max()].set_index("zone")
        print("\nRound 15 by zone:")
        print(last[["priority", "demand_a", "q1", "q2", "not_riding"]].to_string())