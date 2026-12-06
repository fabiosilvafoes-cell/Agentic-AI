"""
Phase 5.2 - Agentic VeloGrid: Observe -> Recall -> Plan -> Act -> Reflect -> Update.

Every round:
  OBSERVE  - read the current state: round, rival fleet and its change, demand in
             priority vs central zones, riders, last profit, city rules in force
  RECALL   - read its own memory: the last 3 rounds (plan vs outcome) and lessons
  PLAN     - the LLM chooses a STRATEGY (two parameters), helped by a menu of options
             whose profit and PAER were computed by the Python tools:
               total_fleet        : 0-800 scooters (above 750 -> 15% discount)
               priority_shift_pct : -50..+50, more or fewer scooters in the 3 priority
                                    zones than the profit-optimal split
  ACT      - the tools turn the strategy into scooters per zone (plan_fleet)
  ...the market and the commuters play the round...
  REFLECT  - the LLM compares what it expected with what happened and writes a lesson
  UPDATE   - the lesson and the intention for next round are stored in memory and
             shown in the next PLAN prompt

Two information versions (kept to compare them in the report):
  v1 - option menu shows only expected profit, PAER and discount; reflection prompt
       lists the outcome numbers.
  v2 - option menu ALSO shows a service-risk column (expected bad rides in priority
       zones, computed by a tool); the reflection prompt states how many priority-zone
       residents were lost, asks to judge profit AND customers, and lists the only
       actions VeloGrid controls (fleet size and priority shift - not prices).
  v2 was introduced after the v1 test with Groq: the LLM judged a round "good" while
  30% of priority-zone residents had stopped riding, invented causes, and proposed
  changing prices (AI log F10-F12).

Phase 5.3: by default both LLM steps run through CrewAI (velogrid/crew.py): the
Strategist is a CrewAI Agent, each step is a Task with output_pydantic = FleetDecision
or Reflection. backend="direct" keeps the 5.2 path (llm.call + own validation).

Golden rule: the LLM never computes numbers. It picks parameters and explains why;
every quantity, profit and PAER comes from Python. If the LLM fails or answers in an
invalid format, VeloGrid falls back to the profit rule for that round (logged).
"""
import math
from typing import Literal

from pydantic import BaseModel, Field

from velogrid.config import (C1, CENTRAL_ZONES, DISCOUNT_THRESHOLD, MAX_WAIT_MIN, PRIORITY_ZONES,
                             SPILLOVER, SPILLOVER_NEAR_MIN, WAIT_BASE_MIN, WAIT_NOISE, ZONES)
from velogrid.firms import Firm
from velogrid.llm import MockLLM, ask_json, get_llm
from velogrid.regulator import paer
from velogrid.rules import best_allocation


# ---------------------------------------------------------------------------
# Typed contracts for the LLM answers
# ---------------------------------------------------------------------------
class FleetDecision(BaseModel):
    total_fleet: int = Field(..., ge=0, le=800, description="total scooters next round")
    priority_shift_pct: int = Field(..., ge=-50, le=50,
                                    description="% more (+) or fewer (-) scooters in priority zones")
    rationale: str = Field(..., max_length=400)
    expected_risk: str = Field("", max_length=200)


class Reflection(BaseModel):
    assessment: Literal["good", "mixed", "bad"]
    cause: str = Field(..., max_length=300)
    lesson: str = Field(..., max_length=300)
    adjust_next: Literal["more_priority", "less_priority", "keep", "reduce_fleet", "increase_fleet"]


# ---------------------------------------------------------------------------
# ACT tool: strategy parameters -> scooters per zone
# ---------------------------------------------------------------------------
def plan_fleet(total: float, shift_pct: float, rival: dict, zones: dict, c: float = C1) -> dict:
    """
    1. profit-optimal split of `total` scooters given the rival's fleet (Lagrange tool);
    2. multiply the priority zones by (1 + shift%) and take the difference from / give it
       to the other zones in proportion, so the total stays the same.
    """
    base = best_allocation(rival, total, zones=zones, c=c)
    target = sum(base.values())
    plan = {z: q * (1 + shift_pct / 100) if z in PRIORITY_ZONES else q for z, q in base.items()}
    others = [z for z in plan if z not in PRIORITY_ZONES]
    diff = sum(plan.values()) - target
    other_sum = sum(plan[z] for z in others)
    for z in others:
        plan[z] = max(0.0, plan[z] - diff * plan[z] / other_sum)
    return plan


SYSTEM_PLAN = """You are the Strategist of VeloGrid, an e-scooter operator competing with MetroMove in 10 zones of Porto. Each round (one month) you set two numbers:
- total_fleet: total VeloGrid scooters (0-800);
- priority_shift_pct (-50 to +50): how many more (+) or fewer (-) scooters to put in the three equity-priority zones (Campanha, Aldoar, Rio Tinto) compared with the profit-optimal split. Python tools turn your choice into scooters per zone.
City rules: above 750 scooters you must give a 15% discount in every zone; both firms together are capped (cap shown below; if exceeded, both fleets are cut proportionally).
Commuters who wait too long or pay too much switch operator or stop riding, which lowers next month's demand in their zone; friends spread complaints.
Goal: maximise VeloGrid's total profit over the whole season.
Never do arithmetic: use the option table computed by the tools ("scooters used" can be lower than "total asked" when demand is too low to use them all profitably).
Answer with ONLY one JSON object:
{"total_fleet": int, "priority_shift_pct": int, "rationale": "max 40 words", "expected_risk": "max 20 words"}"""

SYSTEM_REFLECT = """You are the Strategist of VeloGrid reviewing last month's decision.
Compare what you expected with what happened and draw ONE lesson for next month.
Answer with ONLY one JSON object:
{"assessment": "good|mixed|bad", "cause": "max 25 words", "lesson": "max 30 words", "adjust_next": "more_priority|less_priority|keep|reduce_fleet|increase_fleet"}"""

SYSTEM_REFLECT_V2 = """You are the Strategist of VeloGrid reviewing last month's decision.
Judge the round on BOTH profit and customers: residents who stop riding or switch to MetroMove lower next month's demand and profit.
Explain the cause using only the facts given (your fleet, MetroMove's fleet, demand, riders). The only things you control are total_fleet and priority_shift_pct (you do NOT set prices).
Draw ONE lesson for next month.
Answer with ONLY one JSON object:
{"assessment": "good|mixed|bad", "cause": "max 25 words", "lesson": "max 30 words", "adjust_next": "more_priority|less_priority|keep|reduce_fleet|increase_fleet"}"""

REFLECT_WITH_REGULATOR = ("An independent REGULATOR has reviewed your round. Answer its challenge: if the "
                          "COUNTERFACTUAL shows the profit rule would have produced the same outcome, your "
                          "choice did not cause it - do not claim it did.")

OPTION_MENU = [(750, 0), (750, -30), (750, 20), (750, 40), (700, 0), (800, 0)]


class VeloGridAgentic(Firm):
    """VeloGrid run by an LLM through the agentic loop."""

    def __init__(self, model, fleet: dict, llm=None, info: str = "v2", backend: str = "crewai"):
        super().__init__(model, "VeloGrid", C1, fleet)
        self.info = info                   # "v1" or "v2" (see module docstring)
        self.backend = backend             # "crewai" (5.3) or "direct" (5.2: llm.call)
        self.llm = llm or get_llm()
        if backend == "crewai":
            from velogrid.crew import CrewMockLLM, make_strategist
            if isinstance(self.llm, MockLLM):
                self.llm = CrewMockLLM()
            self.agent = make_strategist(self.llm)
        self.llm_log: list[dict] = []      # every LLM attempt (for the AI log / multi-run)
        self.fallbacks = 0
        self.intention = "keep"            # UPDATE output, read by the next PLAN
        self.decision: FleetDecision | None = None

    # ---- one LLM step, through CrewAI or directly ------------------------------
    def ask(self, system: str, user: str, schema, expected: str, max_tokens: int = 400):
        if self.backend == "crewai":
            from velogrid.crew import crew_json
            return crew_json(self.agent, system, user, schema, expected,
                             max_tokens=max_tokens, log=self.llm_log)
        return ask_json(self.llm, system, user, schema, max_tokens=max_tokens, log=self.llm_log)

    # ---- OBSERVE ------------------------------------------------------------
    def observe(self) -> str:
        m = self.model
        zones = m.zones_now()
        demand_idx = lambda group: 100 * sum(zones[z][1] for z in group) / sum(
            a for z, (_, a, _, _, _) in m.base_zones.items() if z in group)
        last = m.city_history[-1]
        prev_rival = m.city_history[-2]["fleet_metromove"] if len(m.city_history) > 1 else None
        rival_now = sum(m.last_fleets["MetroMove"].values())
        change = "" if prev_rival is None else f" (was {prev_rival:.0f})"
        return (f"MetroMove fleet last round: {rival_now:.0f}{change}. "
                f"Demand index (100 = normal): priority zones {demand_idx(PRIORITY_ZONES):.0f}, "
                f"central zones {demand_idx(CENTRAL_ZONES):.0f}. "
                f"Residents riding: {last['riding_%']:.0f}% (priority zones {last['riding_priority_%']:.0f}%). "
                f"Your last profit: {last['profit_velogrid']:,.0f} EUR. "
                f"City cap now: {m.cap} scooters (both firms). "
                f"MetroMove marginal cost: {m.metromove.cost:.0f} EUR (yours: {self.cost:.0f}).")

    # ---- RECALL -------------------------------------------------------------
    def recall(self) -> str:
        return (f"RECALL (your last rounds):\n{self.memory.recall(3)}\n"
                f"LESSONS:\n{self.memory.lessons(3)}\n"
                f"LAST INTENTION: {self.intention}")

    # ---- tools for PLAN -------------------------------------------------------
    def expected_bad_rides(self, plan: dict) -> tuple[float, float]:
        """
        SERVICE-RISK TOOL (v2): expected number of VeloGrid rides with a wait above
        MAX_WAIT_MIN if this plan is used, in priority zones and in total.
        Uses the same wait formula as the commuters (riders / reachable scooters, with
        spillover from linked zones) and the probability that the lognormal daily noise
        pushes the wait above the limit. Riders = CURRENT VeloGrid riders per zone: people
        who stopped riding do not ride this round (they can only rejoin at its end).
        (A first version also counted non-riders and overestimated the risk about 20x;
        found by replaying the Groq run - AI log F14.)
        """
        m = self.model
        bad_prio = bad_total = 0.0
        for z in ZONES:
            people = m.by_zone[z]
            riders = sum(c.operator == "VeloGrid" for c in people)
            if riders == 0:
                continue
            reach = plan[z] + SPILLOVER * sum(plan[n] * min(1.0, SPILLOVER_NEAR_MIN / d["travel_min"])
                                              for n, d in m.transit[z].items())
            if reach <= 0:
                p_bad = 1.0
            else:
                wait = WAIT_BASE_MIN * riders / reach
                z_score = math.log(MAX_WAIT_MIN / wait) / WAIT_NOISE
                p_bad = 0.5 * math.erfc(z_score / math.sqrt(2))     # P(noisy wait > limit)
            bad_total += riders * p_bad
            if z in PRIORITY_ZONES:
                bad_prio += riders * p_bad
        return bad_prio, bad_total

    def option_menu(self) -> str:
        m, rival = self.model, self.model.last_fleets["MetroMove"]
        v2 = self.info == "v2"
        rows = ["id | total asked | scooters used | priority shift | expected profit EUR | PAER | discount"
                + (" | expected bad rides: priority zones / all" if v2 else "")]
        for i, (total, shift) in enumerate(OPTION_MENU, 1):
            plan = plan_fleet(total, shift, rival, m.zones_now(), self.cost)
            _, s = m._market(plan, rival)
            row = (f"{i} | {total} | {sum(plan.values()):.0f} | {shift:+d}% | {s['profit1']:,.0f} | "
                   f"{paer(plan, m.residents):.2f} | {'yes' if s['discount1'] else 'no'}")
            if v2:
                bp, bt = self.expected_bad_rides(plan)
                row += f" | {bp:.0f} / {bt:.0f}"
            rows.append(row)
        return "\n".join(rows)

    # ---- PLAN + ACT (called by the model when firms decide) -------------------
    def decide(self) -> None:
        m = self.model
        user = (f"ROUND {m.steps} of {m.total_rounds}\nOBSERVE: {self.observe()}\n"
                f"{self.recall()}\n"
                f"OPTIONS (computed by tools, assuming MetroMove keeps its last fleet):\n"
                f"{self.option_menu()}"
                f"{m.partner.note_for_strategist() if getattr(m, 'partner', None) else ''}"
                f"\nChoose your strategy for this round.")
        self.decision = self.ask(SYSTEM_PLAN, user, FleetDecision, max_tokens=200,
                                 expected="A FleetDecision JSON object (total_fleet, priority_shift_pct, "
                                          "rationale, expected_risk).")
        rival = m.last_fleets["MetroMove"]
        if self.decision is None:                      # safety net
            self.fallbacks += 1
            self.fleet = best_allocation(rival, DISCOUNT_THRESHOLD, zones=m.zones_now(), c=self.cost)
            self.rationale = "FALLBACK: LLM answer invalid, profit rule used."
            return
        d = self.decision
        self.fleet = plan_fleet(d.total_fleet, d.priority_shift_pct, rival, m.zones_now(), self.cost)
        self.rationale = f"[total {d.total_fleet}, shift {d.priority_shift_pct:+d}%] {d.rationale}"

    # ---- REFLECT + UPDATE (called by the model after the round) ----------------
    def reflect_and_update(self, round_: int) -> None:
        r = self.memory.get(round_)
        prev = self.model.city_history[-2]["fleet_metromove"] if len(self.model.city_history) > 1 else None
        err = r.profit_error_pct
        user = (f"REFLECT on round {round_}.\n"
                f"PLAN: fleet {r.fleet_total:.0f}; {r.rationale or 'initial fleet'}; "
                f"expected profit {r.expected_profit:,.0f} EUR.\n"
                f"OUTCOME: realised profit {r.realised_profit:,.0f} EUR"
                f"{'' if err is None else f' ({err:+.1f}% vs expected)'}; PAER {r.paer:.2f}; "
                f"riding in priority zones {r.riding_priority_pct:.0f}%; bad rides {r.bad_rides}; "
                f"discount {'yes' if r.discount else 'no'}; "
                f"guardrail {'TRIGGERED (equity cost ' + str(r.equity_cost_eur) + ' EUR)' if r.guardrail_triggered else 'no'}; "
                f"MetroMove fleet {r.rival_fleet_total:.0f}{'' if prev is None else f' (was {prev:.0f})'}.")
        system = SYSTEM_REFLECT
        if self.info == "v2":
            z = [row for row in self.model.zone_history if row["round"] == round_]
            prio = [row for row in z if row["priority"]]
            residents = sum(row["residents"] for row in prio)
            lost = sum(row["not_riding"] for row in prio)
            switched = sum(row["switched"] for row in prio)
            user += (f"\nCUSTOMERS in priority zones: {lost} of {residents} residents are not riding "
                     f"after this round; {switched} switched operator this round.")
            system = SYSTEM_REFLECT_V2
        reg = getattr(self.model, "regulator", None)
        if reg is not None:                                   # Phase 6.1: independent critic
            user += reg.note_for_strategist()
            system = system.replace("Draw ONE lesson", REFLECT_WITH_REGULATOR + "\nDraw ONE lesson")
        ref = self.ask(system, user, Reflection, max_tokens=150,
                       expected="A Reflection JSON object (assessment, cause, lesson, adjust_next).")
        if ref is None:
            self.memory.add_lesson(round_, "(reflection failed)")
            return
        self.memory.add_lesson(round_, f"[{ref.assessment}] {ref.lesson} Cause: {ref.cause}")
        self.intention = ref.adjust_next                       # UPDATE