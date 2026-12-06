"""
Phase 4 - The city simulation (Mesa).

VERSION 4.1: commuters only. The two firms' fleets are given as fixed inputs, so we
can test how commuters react and how word of mouth spreads. Firms that decide
every round are added in 4.2, and the full round loop with data collection in 4.3.

Run from the project root:  uv run python -m velogrid.model
"""
import math

import pandas as pd
from mesa import Model

from velogrid.commuters import (METROMOVE, OPERATORS, VELOGRID, Commuter,
                                build_social_network)
from velogrid.config import (PRICE_TOL_RANGE, PRICE_TOL_RANGE_PRIORITY, SEED,
                             TOLERANCE_RANGE, WAIT_BASE_MIN, ZONES)
from velogrid.market import city_equilibrium
from velogrid.regulator import residents_by_zone
from velogrid.rules import regulated_outcome


class CityModel(Model):
    def __init__(self, q1_by_zone: dict, q2_by_zone: dict, seed: int = SEED):
        super().__init__(rng=seed)
        self.fleets = {VELOGRID: dict(q1_by_zone), METROMOVE: dict(q2_by_zone)}
        self.residents = residents_by_zone()
        eq_price = city_equilibrium().set_index("zone")["price"].to_dict()

        # Create commuters zone by zone
        for zone, n in self.residents.items():
            low, high = PRICE_TOL_RANGE_PRIORITY if ZONES[zone][2] else PRICE_TOL_RANGE
            for _ in range(n):
                Commuter(self, zone,
                         tolerance=self.random.uniform(*TOLERANCE_RANGE),
                         max_price=eq_price[zone] * self.random.uniform(low, high))
        self.commuters = list(self.agents)
        self.social_network = build_social_network(self.commuters, seed=seed)

        # Initial operator: chosen in proportion to each firm's scooters in the zone
        for c in self.commuters:
            q1, q2 = self.fleet(c.zone, VELOGRID), self.fleet(c.zone, METROMOVE)
            if q1 + q2 > 0:
                c.operator = VELOGRID if self.random.random() < q1 / (q1 + q2) else METROMOVE

        self.history: list[dict] = []
        self._prepare_round()

    # ---- what a commuter sees ---------------------------------------------
    def fleet(self, zone: str, op: str) -> float:
        return self.fleets[op].get(zone, 0.0)

    def service(self, zone: str, op: str) -> tuple[float, float]:
        """(expected wait in minutes, price paid) for a rider of `op` in `zone`."""
        fleet = self.fleet(zone, op)
        if fleet <= 0:
            return math.inf, self.prices[op][zone]
        riders = max(1, self.riders[op][zone])
        return WAIT_BASE_MIN * riders / fleet, self.prices[op][zone]

    def _prepare_round(self) -> None:
        """Prices (after city rules) and rider counts at the start of the round."""
        df, self.market_summary = regulated_outcome(self.fleets[VELOGRID],
                                                    self.fleets[METROMOVE])
        df = df.set_index("zone")
        self.prices = {VELOGRID: df["price1"].to_dict(), METROMOVE: df["price2"].to_dict()}
        self.riders = {op: {z: 0 for z in ZONES} for op in OPERATORS}
        for c in self.commuters:
            if c.operator:
                self.riders[c.operator][c.zone] += 1

    # ---- one round ----------------------------------------------------------
    def step(self) -> None:
        self._prepare_round()
        self.agents.shuffle_do("experience")   # everyone rides first...
        self.agents.shuffle_do("decide")       # ...then everyone reacts
        self._record()

    def _record(self) -> None:
        for zone in ZONES:
            people = [c for c in self.commuters if c.zone == zone]
            self.history.append({
                "round": self.steps, "zone": zone, "priority": ZONES[zone][2],
                "residents": len(people),
                "riders_velogrid": sum(c.operator == VELOGRID for c in people),
                "riders_metromove": sum(c.operator == METROMOVE for c in people),
                "not_riding": sum(c.operator is None for c in people),
                "bad_rides": sum(c.bad for c in people),
                "switched": sum(c.last_action == "switch" for c in people),
                "dropped": sum(c.last_action == "drop" for c in people),
                "rejoined": sum(c.last_action == "rejoin" for c in people),
                "moved_by_friends": sum(c.last_action in ("switch", "drop")
                                        and getattr(c, "reason", "") == "friends"
                                        for c in people),
            })

    def results(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)


# ---------------------------------------------------------------------------
# Test: stable market vs. VeloGrid cutting service in the periphery
# ---------------------------------------------------------------------------
def run_scenario(q1: dict, q2: dict, rounds: int = 10) -> pd.DataFrame:
    model = CityModel(q1, q2)
    for _ in range(rounds):
        model.step()
    return model.results()


if __name__ == "__main__":
    from velogrid.config import PRIORITY_ZONES
    from velogrid.rules import best_allocation

    pd.set_option("display.width", 160)
    eq = city_equilibrium().set_index("zone")
    q2 = eq["q2"].to_dict()
    q1 = best_allocation(q2, 750)

    # Scenario B: VeloGrid halves its fleet in the 3 priority zones and moves it to the centre
    q1_cut = dict(q1)
    moved = 0.0
    for z in PRIORITY_ZONES:
        moved += q1_cut[z] / 2
        q1_cut[z] /= 2
    for z in ["Trindade", "Aliados", "Boavista"]:
        q1_cut[z] += moved / 3

    for name, plan in [("A. Balanced plan (profit-best 750)", q1),
                       ("B. Periphery cut (priority zones halved)", q1_cut)]:
        res = run_scenario(plan, q2)
        city = res.groupby("round")[["riders_velogrid", "riders_metromove", "not_riding",
                                     "bad_rides", "switched", "dropped", "rejoined",
                                     "moved_by_friends"]].sum()
        last = res[res["round"] == res["round"].max()].set_index("zone")
        last["active_%"] = 100 * (1 - last["not_riding"] / last["residents"])
        print(f"\n=== {name} ===")
        print(city.to_string())
        print("\nActive riders by zone after 10 rounds (%):")
        print(last["active_%"].round(0).astype(int).to_string())