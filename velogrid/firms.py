"""
Phase 4.2 - Company agents WITHOUT an LLM (simple rules).

Every round, each firm looks at what happened in the previous round and chooses how
many scooters to put in each zone for the next round.

  * MetroMove (rival, always rule-based):
      in each zone it moves HALFWAY towards its best response to VeloGrid's last
      fleet, using the current demand of the zone. If that would exceed 750 scooters
      in total, it scales down to 750 to avoid the 15% discount.

  * VeloGrid, rule-based baseline (later replaced by the LLM crew in Phase 5):
      chooses the most profitable split of at most 750 scooters across zones, given
      MetroMove's last fleet and the current demand (rules.best_allocation).
      This is a myopic profit maximiser: it reacts to today's numbers and has no
      memory. It is the benchmark the agentic LLM version will be compared with.

Both firms decide AT THE SAME TIME: each sees only the rival's fleet of the
previous round (model.last_fleets), never the rival's new decision.
Firms observe the CURRENT demand of each zone, a_v,t (see CityModel.zones_now):
when residents stop riding, the zone's demand falls.
"""
from mesa import Agent

from velogrid.config import B_ZONE, C1, C2, DISCOUNT_THRESHOLD
from velogrid.market import best_response
from velogrid.memory import AgentMemory
from velogrid.rules import best_allocation

ADJUST_SPEED = 0.5   # MetroMove closes half the gap to its best response each round


class Firm(Agent):
    """Common parts of both companies."""

    def __init__(self, model, name: str, cost: float, fleet: dict):
        super().__init__(model)
        self.name = name
        self.cost = cost
        self.fleet = dict(fleet)       # scooters per zone for the current round
        self.profit = 0.0              # profit of the last round
        self.rationale = ""            # why this plan (filled by the LLM from Phase 5.3)
        self.memory = AgentMemory()    # Phase 5.1: decisions and outcomes, round by round

    def total_fleet(self) -> float:
        return sum(self.fleet.values())


class MetroMoveRules(Firm):
    def __init__(self, model, fleet: dict):
        super().__init__(model, "MetroMove", C2, fleet)

    def decide(self) -> None:
        rival = self.model.last_fleets["VeloGrid"]
        zones = self.model.zones_now()
        new = {}
        for z, (_, a, _, _, _) in zones.items():
            target = best_response(rival[z], a, B_ZONE, self.cost)
            new[z] = self.fleet[z] + ADJUST_SPEED * (target - self.fleet[z])
        total = sum(new.values())
        if total > DISCOUNT_THRESHOLD:                  # stay out of the discount
            new = {z: q * DISCOUNT_THRESHOLD / total for z, q in new.items()}
        self.fleet = new


class VeloGridRules(Firm):
    def __init__(self, model, fleet: dict):
        super().__init__(model, "VeloGrid", C1, fleet)

    def decide(self) -> None:
        self.fleet = best_allocation(self.model.last_fleets["MetroMove"], DISCOUNT_THRESHOLD,
                                     zones=self.model.zones_now(), c=self.cost)


class VeloGridStatic(Firm):
    """Test firm: keeps its starting fleet forever (never reacts).
    Used to isolate commuter behaviour, e.g. a periphery cut that is never undone."""

    def __init__(self, model, fleet: dict):
        super().__init__(model, "VeloGrid", C1, fleet)

    def decide(self) -> None:
        pass