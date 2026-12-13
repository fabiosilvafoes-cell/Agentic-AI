"""
Phase 4 - The city simulation (Mesa).

ONE ROUND (tick) = one month:
  0. SHOCK         - optional: from `shock_round` on, MetroMove's cost drops to 22 EUR
                     and the city cap tightens to 1,150
  1. FIRMS DECIDE  - both firms choose scooters per zone at the same time, each seeing
                     only the rival's fleet of the previous round
  2. GUARDRAIL     - optional: if VeloGrid's PAER < threshold, scooters are moved to
                     priority zones (equity_rebalance) and the profit cost is recorded.
                     Phase 6.2: with `partner=True` the Managing Partner applies this
                     rule and writes an executive brief (LLM) when it fires
  3. MARKET        - city rules (cap, 15% discount), prices and profits per zone
  4. COMMUTERS     - everyone rides (wait, price), then reacts to friends
  5. DEMAND UPDATE - a_v,t+1 = a_v x share of residents still riding
  6. RECORD        - one row per zone + one row for the city
  7. MEMORY        - VeloGrid stores its plan (step 1) and the outcome (step 7)
  7b. REGULATOR    - optional (Phase 6.1): audits the round with deterministic tools
                     (HHI, predatory pricing, coverage/PAER) and a COUNTERFACTUAL
                     (same round replayed with the profit rule); an LLM critic writes
                     the review and tests the Strategist's claim
  8. REFLECT       - agentic VeloGrid only: the LLM reviews the round and updates
                     (with a regulator, it also reads the regulator's review)

The transit network matters through SPILLOVER: a rider can also use scooters parked
in zones linked to theirs; nearby links (<= 10 min) count fully, longer ones less.
In the radial network a peripheral zone has only Trindade, far away, as neighbour;
in the small-world mesh it has several closer ones.
"""
import math

import pandas as pd
from mesa import Model

from velogrid.commuters import (METROMOVE, OPERATORS, VELOGRID, Commuter,
                                build_social_network)
from velogrid.config import (B_ZONE, C2, CENTRAL_ZONES, FLEET_CAP, PRICE_TOL_RANGE,
                             PRICE_TOL_RANGE_PRIORITY, PRIORITY_ZONES, SEED, SHOCK_C2,
                             SHOCK_CAP, SPILLOVER, SPILLOVER_NEAR_MIN, TOLERANCE_RANGE,
                             WAIT_BASE_MIN, ZONES)
from velogrid.firms import MetroMoveRules, VeloGridRules
from velogrid.market import city_equilibrium
from velogrid.network import build_networks
from velogrid.regulator import (equity_rebalance, hhi_by_zone, paer,
                                predatory_pricing, residents_by_zone)
from velogrid.rules import best_allocation, regulated_outcome


class CityModel(Model):
    def __init__(self, network: str = "small_world", seed: int = SEED,
                 velogrid_cls=VeloGridRules, cut_fraction: float = 0.0,
                 shock_round: int | None = None, paer_threshold: float | None = None,
                 cap_rule: str = "proportional", velogrid_kwargs: dict | None = None,
                 total_rounds: int = 10, regulator: bool = False,
                 regulator_kwargs: dict | None = None, partner: bool = False,
                 partner_kwargs: dict | None = None,
                 shock_c2: float = SHOCK_C2, shock_cap: float | None = SHOCK_CAP):
        super().__init__(rng=seed)
        self.base_zones = ZONES
        self.total_rounds = total_rounds
        self.params = dict(network=network, seed=seed, velogrid=velogrid_cls.__name__,
                           agent_info=(velogrid_kwargs or {}).get("info", "v2")
                           if velogrid_cls.__name__ == "VeloGridAgentic" else None,
                           llm_backend=(velogrid_kwargs or {}).get("backend", "crewai")
                           if velogrid_cls.__name__ == "VeloGridAgentic" else None,
                           cut_fraction=cut_fraction, shock_round=shock_round,
                           paer_threshold=paer_threshold, cap_rule=cap_rule,
                           regulator=regulator, partner=partner,
                           shock_c2=shock_c2 if shock_round else None,
                           shock_cap=shock_cap if shock_round else None)
        self.transit = build_networks()[network]
        self.residents = residents_by_zone()
        self.active_share = {z: 1.0 for z in ZONES}
        self.cap, self.cap_rule = FLEET_CAP, cap_rule
        self.shock_round, self.paer_threshold = shock_round, paer_threshold
        # Phase 7.3: the shock can be split into its two parts
        #   shock_c2  = MetroMove's subsidised cost (45 = no subsidy)
        #   shock_cap = new city cap (None = cap unchanged)
        self.shock_c2, self.shock_cap = shock_c2, shock_cap

        # Starting fleets: MetroMove at equilibrium, VeloGrid at its best 750 split,
        # optionally with a share of priority-zone scooters moved to the centre
        eq = city_equilibrium().set_index("zone")
        q2_start = eq["q2"].to_dict()
        q1_start = best_allocation(q2_start, 750)
        if cut_fraction > 0:
            moved = sum(q1_start[z] * cut_fraction for z in PRIORITY_ZONES)
            for z in PRIORITY_ZONES:
                q1_start[z] *= (1 - cut_fraction)
            for z in CENTRAL_ZONES:
                q1_start[z] += moved / len(CENTRAL_ZONES)
        self.velogrid = velogrid_cls(self, q1_start, **(velogrid_kwargs or {}))
        self.metromove = MetroMoveRules(self, q2_start)
        self.last_fleets = {VELOGRID: dict(q1_start), METROMOVE: dict(q2_start)}

        # Commuters and friendship network
        eq_price = eq["price"].to_dict()
        for zone, n in self.residents.items():
            low, high = PRICE_TOL_RANGE_PRIORITY if ZONES[zone][2] else PRICE_TOL_RANGE
            for _ in range(n):
                Commuter(self, zone, tolerance=self.random.uniform(*TOLERANCE_RANGE),
                         max_price=eq_price[zone] * self.random.uniform(low, high))
        self.commuters = list(self.agents_by_type[Commuter])
        self.by_zone = {z: [c for c in self.commuters if c.zone == z] for z in ZONES}
        self.social_network = build_social_network(self.commuters, seed=seed)
        for c in self.commuters:
            q1, q2 = q1_start[c.zone], q2_start[c.zone]
            c.operator = VELOGRID if self.random.random() < q1 / (q1 + q2) else METROMOVE

        self.zone_history: list[dict] = []
        self.city_history: list[dict] = []

        # Phase 6.1: independent regulator (deterministic audit + LLM critic)
        self.regulator = None
        if regulator:
            from velogrid.regulator_agent import RegulatorAgent
            self.regulator = RegulatorAgent(self, **(regulator_kwargs or {}))

        # Phase 6.2: Managing Partner applies the protection rule (replaces the plain guardrail)
        self.partner = None
        if partner:
            from velogrid.partner import ManagingPartner
            self.partner = ManagingPartner(self, **(partner_kwargs or {}))

    # ---- what agents can see ------------------------------------------------
    def zones_now(self) -> dict:
        """Zones with their CURRENT demand: a_v,t = a_v x share of residents riding."""
        return {z: (t, a * self.active_share[z], p, lat, lon)
                for z, (t, a, p, lat, lon) in ZONES.items()}

    def fleet(self, zone: str, op: str) -> float:
        """Scooters actually on the street (after the cap) for `op` in `zone`."""
        return self.on_street[op].get(zone, 0.0)

    def reachable_fleet(self, zone: str, op: str) -> float:
        """Own zone's scooters + a share of scooters in linked zones (spillover)."""
        extra = sum(self.fleet(n, op) * min(1.0, SPILLOVER_NEAR_MIN / d["travel_min"])
                    for n, d in self.transit[zone].items())
        return self.fleet(zone, op) + SPILLOVER * extra

    def service(self, zone: str, op: str) -> tuple[float, float]:
        """(expected wait in minutes, price paid) for a rider of `op` in `zone`."""
        reach = self.reachable_fleet(zone, op)
        if reach <= 0:
            return math.inf, self.prices[op][zone]
        riders = max(1, self.riders[op][zone])
        return WAIT_BASE_MIN * riders / reach, self.prices[op][zone]

    # ---- one round ----------------------------------------------------------
    def step(self) -> None:
        # 0. shock
        if self.shock_round and self.steps == self.shock_round:
            self.metromove.cost = self.shock_c2
            if self.shock_cap is not None:
                self.cap = self.shock_cap

        # 1. firms decide at the same time (from round 2 on)
        if self.steps > 1:
            self.last_fleets = {VELOGRID: dict(self.velogrid.fleet),
                                METROMOVE: dict(self.metromove.fleet)}
            self.metromove.decide()
            self.velogrid.decide()

        # 1b. MEMORY: VeloGrid stores its plan and the profit it expects, assuming
        #     MetroMove keeps last round's fleet (what VeloGrid can know when deciding)
        expected = self._market(self.velogrid.fleet, self.last_fleets[METROMOVE])[1]["profit1"]
        self.velogrid.memory.add_plan(self.steps, self.velogrid.fleet, expected,
                                      self.velogrid.rationale)

        # 2. equity guardrail (Managing Partner rule; the LLM version comes in Phase 6)
        self.guardrail = {"triggered": False, "paer_before": None, "equity_cost_eur": 0.0}
        if self.partner is not None:                  # Phase 6.2: Managing Partner
            self.partner.check_and_correct(self.steps)
        elif self.paer_threshold is not None:
            r = equity_rebalance(self.velogrid.fleet, self.metromove.fleet,
                                 threshold=self.paer_threshold, residents=self.residents)
            if r["triggered"]:
                before = self._profit1(self.velogrid.fleet)
                self.velogrid.fleet = r["new_plan"]
                self.guardrail = {"triggered": True, "paer_before": r["paer_before"],
                                  "equity_cost_eur": round(before - self._profit1(r["new_plan"]), 2)}

        # 2b. COUNTERFACTUAL for the regulator: the same round with the profit rule
        #     (played on a saved state, then the state is restored, so the real round
        #     is exactly the same with or without the regulator)
        self.counterfactual = None
        if self.regulator is not None:
            rule_plan = best_allocation(self.last_fleets[METROMOVE], 750,
                                        zones=self.zones_now(), c=self.velogrid.cost)
            self.counterfactual = self.play_counterfactual(rule_plan)

        # 3-5. market, commuters, demand for next round
        df, summary = self._play()

        # 6. record
        self._record(df, summary)
        if self.partner is not None:
            g = self.partner.last_brief
            b = g.get("brief") or {}
            self.city_history[-1].update({
                "mp_paer_plan": g["paer_before"], "mp_paer_after": g["paer_after"],
                "mp_scooters_moved": g["scooters_moved"], "mp_llm_called": g["llm_called"],
                "mp_number_errors": len(b.get("number_errors", []))})

        # 7. MEMORY: VeloGrid stores what actually happened
        last = self.city_history[-1]
        self.velogrid.memory.add_outcome(
            self.steps, realised_profit=last["profit_velogrid"], paer=last["paer_velogrid"],
            riding_priority_pct=last["riding_priority_%"], bad_rides=last["bad_rides"],
            discount=last["discount_velogrid"], guardrail_triggered=last["guardrail_triggered"],
            equity_cost_eur=last["equity_cost_eur"], rival_fleet_total=last["fleet_metromove"])

        # 7b. REGULATOR: audit + critic (its review is read by the reflection below)
        if self.regulator is not None:
            self.regulator.review(self.steps, df)

        # 8. REFLECT + UPDATE (only the agentic LLM version does this)
        if hasattr(self.velogrid, "reflect_and_update"):
            self.velogrid.reflect_and_update(self.steps)

    def _play(self):
        """Steps 3-5 of a round: market, commuters, demand for next round."""
        # 3. market after the city rules
        df, summary = self._market(self.velogrid.fleet, self.metromove.fleet)
        self.on_street = {VELOGRID: df["q1"].to_dict(), METROMOVE: df["q2"].to_dict()}
        self.prices = {VELOGRID: df["price1"].to_dict(), METROMOVE: df["price2"].to_dict()}
        self.velogrid.profit, self.metromove.profit = summary["profit1"], summary["profit2"]
        self.riders = {op: {z: sum(c.operator == op for c in self.by_zone[z]) for z in ZONES}
                       for op in OPERATORS}

        # 4. commuters ride, then react to their friends
        self.agents_by_type[Commuter].shuffle_do("experience")
        self.agents_by_type[Commuter].shuffle_do("decide")

        # 5. demand for next round
        for z, people in self.by_zone.items():
            self.active_share[z] = sum(c.operator is not None for c in people) / len(people)
        return df, summary

    # ---- counterfactual: "what would the profit rule have done this round?" ------
    COMMUTER_STATE = ("operator", "rode_with", "bad", "wait", "price_paid", "last_action", "reason")

    def _save_state(self) -> dict:
        return {"random": self.random.getstate(), "rng": self.rng.bit_generator.state,
                "commuters": [{k: getattr(c, k, None) for k in self.COMMUTER_STATE}
                              for c in self.commuters],
                "active_share": dict(self.active_share),
                "fleet": dict(self.velogrid.fleet),
                "profits": (self.velogrid.profit, self.metromove.profit),
                "street": {k: getattr(self, k, None) for k in ("on_street", "prices", "riders")}}

    def _restore_state(self, s: dict) -> None:
        self.random.setstate(s["random"])
        self.rng.bit_generator.state = s["rng"]
        for c, st in zip(self.commuters, s["commuters"]):
            for k, v in st.items():
                setattr(c, k, v)
        self.active_share = s["active_share"]
        self.velogrid.fleet = s["fleet"]
        self.velogrid.profit, self.metromove.profit = s["profits"]
        for k, v in s["street"].items():
            setattr(self, k, v)

    def play_counterfactual(self, velogrid_plan: dict) -> dict:
        """Play this round with `velogrid_plan` (same rival, same random draws), measure
        the outcome, then restore everything. Deterministic tool used by the regulator."""
        saved = self._save_state()
        self.velogrid.fleet = dict(velogrid_plan)
        df, summary = self._play()
        prio = [c for z in PRIORITY_ZONES for c in self.by_zone[z]]
        out = {"profit_velogrid": round(summary["profit1"], 2),
               "paer_velogrid": round(paer(df["q1"].to_dict(), self.residents), 3),
               "riding_priority_%": round(100 * sum(c.operator is not None for c in prio) / len(prio), 1),
               "lost_priority": sum(c.operator is None for c in prio),
               "switched_priority": sum(c.last_action == "switch" for c in prio),
               "bad_rides": sum(c.bad for c in self.commuters)}
        self._restore_state(saved)
        return out

    def _market(self, q1: dict, q2: dict):
        df, summary = regulated_outcome(q1, q2, zones=self.zones_now(),
                                        c2=self.metromove.cost, cap=self.cap,
                                        cap_rule=self.cap_rule)
        return df.set_index("zone"), summary

    def _profit1(self, q1: dict) -> float:
        return self._market(q1, self.metromove.fleet)[1]["profit1"]

    # ---- data collection ------------------------------------------------------
    def _record(self, df: pd.DataFrame, summary: dict) -> None:
        zones_now = self.zones_now()
        q1, q2 = self.on_street[VELOGRID], self.on_street[METROMOVE]
        hhi = hhi_by_zone(q1, q2).set_index("zone")
        pred = predatory_pricing(df.reset_index(), self.transit,
                                 c2=self.metromove.cost).set_index("zone")
        cs_total = 0.0
        for z in ZONES:
            people = self.by_zone[z]
            total_q = q1[z] + q2[z]
            cs = 0.5 * B_ZONE * total_q ** 2           # consumer surplus, linear demand
            cs_total += cs
            waits = [c.wait for c in people if c.wait is not None and math.isfinite(c.wait)]
            self.zone_history.append({
                **self.params, "round": self.steps, "zone": z, "priority": ZONES[z][2],
                "demand_a": round(zones_now[z][1], 2),
                "q1": round(q1[z], 2), "q2": round(q2[z], 2),
                "market_price": df.loc[z, "market_price"],
                "profit1": df.loc[z, "profit1"], "profit2": df.loc[z, "profit2"],
                "consumer_surplus": round(cs, 2),
                "hhi": hhi.loc[z, "hhi"], "dominance": hhi.loc[z, "dominance"],
                "predatory": bool(pred.loc[z, "predatory1"] or pred.loc[z, "predatory2"]),
                "residents": len(people),
                "riders_velogrid": sum(c.operator == VELOGRID for c in people),
                "riders_metromove": sum(c.operator == METROMOVE for c in people),
                "not_riding": sum(c.operator is None for c in people),
                "avg_wait_min": round(sum(waits) / len(waits), 1) if waits else None,
                "bad_rides": sum(c.bad for c in people),
                "switched": sum(c.last_action == "switch" for c in people),
                "dropped": sum(c.last_action == "drop" for c in people),
                "rejoined": sum(c.last_action == "rejoin" for c in people),
            })
        market_fleet = {z: q1[z] + q2[z] for z in ZONES}
        self.city_history.append({
            **self.params, "round": self.steps,
            "shock_active": self.metromove.cost != C2,
            "fleet_velogrid": summary["fleet1"], "fleet_metromove": summary["fleet2"],
            "profit_velogrid": summary["profit1"], "profit_metromove": summary["profit2"],
            "discount_velogrid": summary["discount1"], "discount_metromove": summary["discount2"],
            "cap_binding": summary["cap_binding"],
            "consumer_surplus": round(cs_total, 2),
            "paer_velogrid": round(paer(q1, self.residents), 3),
            "paer_market": round(paer(market_fleet, self.residents), 3),
            "guardrail_triggered": self.guardrail["triggered"],
            "equity_cost_eur": self.guardrail["equity_cost_eur"],
            "zones_dominated": int(hhi["dominance"].sum()),
            "predatory_flags": int((pred["predatory1"] | pred["predatory2"]).sum()),
            "riding_%": round(100 * sum(c.operator is not None for c in self.commuters)
                              / len(self.commuters), 1),
            "riding_priority_%": round(100 * sum(c.operator is not None for z in PRIORITY_ZONES
                                                 for c in self.by_zone[z])
                                       / sum(len(self.by_zone[z]) for z in PRIORITY_ZONES), 1),
            "bad_rides": sum(c.bad for c in self.commuters),
            "switched": sum(c.last_action == "switch" for c in self.commuters),
            "dropped": sum(c.last_action == "drop" for c in self.commuters),
        })

    def results(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return pd.DataFrame(self.city_history), pd.DataFrame(self.zone_history)