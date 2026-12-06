"""
Phase 6.2 - The Managing Partner and the protection rule (SDG guardrail).

The Managing Partner stands between the Strategist's plan and the street. Every
round, BEFORE the market opens:

  1. CHECK   (tool)  PAER of the Strategist's plan vs the SDG threshold (default 0.90).
                     PAER = scooters per resident in the priority zones (Campanha,
                     Aldoar, Rio Tinto) / the same in the central zones. It is our
                     indicator for SDG 10 (reduced inequalities) and SDG 11.2
                     (accessible transport for all).
  2. CORRECT (tool)  if PAER < threshold: equity_rebalance moves scooters, half a
                     scooter at a time, from the best-served central zone to the
                     worst-served priority zone until PAER reaches the threshold.
                     Same total fleet (750 rule respected). The profit lost is the
                     "cost of equity", charged to the round.
                     HARD RULE: the correction is applied by Python. No LLM can veto it.
  3. BRIEF   (LLM)   only when the rule fired or the Regulator escalated last round:
                     CrewAI Agent "Managing Partner", output_pydantic = ExecutiveBrief.
                     It explains the decision for the board (SDGs, cost of equity),
                     answers the Regulator and gives one instruction to the Strategist.
                     Numbers it reports are checked against the tools; mismatches are
                     counted (number accuracy for Phase 7) and replaced by tool values.
  4. FEEDBACK        the correction and the instruction appear in the Strategist's next
                     PLAN prompt, so the Strategist can avoid being corrected again.
"""
from typing import Literal

from pydantic import BaseModel, Field

from velogrid.config import PAER_DEFAULT
from velogrid.llm import MockLLM, ask_json, get_llm
from velogrid.regulator import equity_rebalance, paer
from velogrid.rules import best_allocation

PRIMARY_SDGS = ["SDG 10", "SDG 11"]


class ExecutiveBrief(BaseModel):
    decision: Literal["approve", "approve_with_correction"]
    primary_sdgs: list[Literal["SDG 10", "SDG 11"]] = Field(..., min_length=1, max_length=2)
    sdg_justification: str = Field(..., max_length=400)
    paer_value: float = Field(..., ge=0, le=5)          # PAER of the Strategist's plan
    paer_after: float = Field(..., ge=0, le=5)          # PAER after the correction
    equity_cost_eur: float
    response_to_regulator: str = Field(..., max_length=300)
    message_to_strategist: str = Field(..., max_length=300)


SYSTEM_PARTNER = """You are the Managing Partner of VeloGrid. You sign off the Strategist's monthly fleet plan for the board.
The company has an SDG commitment: SDG 10 (reduced inequalities) and SDG 11.2 (accessible transport for all), measured by PAER (scooters per resident in the priority zones Campanha, Aldoar and Rio Tinto divided by the same in the central zones).
PROTECTION RULE (already applied by the tools, you cannot change it): if the plan's PAER is below the threshold, scooters are moved from central to priority zones until PAER reaches the threshold; the lost profit is the cost of equity.
Copy the numbers exactly from the GUARDRAIL table. Never compute new numbers.
1. decision: "approve_with_correction" if the rule fired, else "approve".
2. sdg_justification: why the correction (or no correction) serves the SDG commitment, and whether the cost of equity is acceptable.
3. response_to_regulator: answer the Regulator's last review in one sentence.
4. message_to_strategist: ONE concrete instruction for next month using the levers it controls (total_fleet, priority_shift_pct). Base it on the profit-rule PAER line: do not ask for a positive shift if the profit-optimal split already complies (over-complying costs profit).
Answer with ONLY one JSON object:
{"decision": "approve|approve_with_correction", "primary_sdgs": ["SDG 10", "SDG 11"], "sdg_justification": "max 45 words", "paer_value": number, "paer_after": number, "equity_cost_eur": number, "response_to_regulator": "max 30 words", "message_to_strategist": "max 30 words"}"""


def cost_words(c: float) -> str:
    """Plain words for the cost of equity (it can be negative: the correction can RAISE
    profit when the plan was badly allocated, e.g. after the 50% cut)."""
    if c < 0:
        return f"{c:.2f} EUR (negative: the correction RAISED profit by {-c:,.0f} EUR)"
    return f"{c:.2f} EUR (profit lost)"


class ManagingPartner:
    """Protection rule (deterministic) + executive brief (LLM). One per simulation."""

    def __init__(self, model, llm=None, backend: str = "crewai",
                 threshold: float = PAER_DEFAULT):
        self.model = model
        self.threshold = threshold
        self.backend = backend
        self.llm = llm or get_llm(max_tokens=400)
        if backend == "crewai":
            from velogrid.crew import CrewMockLLM, make_agent
            if isinstance(self.llm, MockLLM):
                self.llm = CrewMockLLM()
            self.agent = make_agent(
                self.llm, role="Managing Partner",
                goal="Sign off VeloGrid's plan so it is profitable AND meets the SDG equity commitment",
                backstory=("You are VeloGrid's Managing Partner and answer to the board and the city. "
                           "You never do arithmetic: you copy numbers from the tool tables. "
                           "You answer only with JSON."))
        self.llm_log: list[dict] = []
        self.briefs: list[dict] = []
        self.number_errors = 0
        self.last_brief: dict | None = None

    # ---- 1 + 2. CHECK and CORRECT (deterministic) --------------------------------
    def check_and_correct(self, round_: int) -> dict:
        m = self.model
        plan = dict(m.velogrid.fleet)
        r = equity_rebalance(plan, m.metromove.fleet, threshold=self.threshold,
                             residents=m.residents)
        g = {"round": round_, "threshold": self.threshold, "triggered": r["triggered"],
             "paer_before": r["paer_before"], "paer_after": r["paer_after"],
             "scooters_moved": r["scooters_moved"], "equity_cost_eur": 0.0}
        # benchmark (tool): would the plain profit-optimal split have complied this round?
        rule_plan = best_allocation(m.last_fleets["MetroMove"], 750, zones=m.zones_now(),
                                    c=m.velogrid.cost)
        g["paer_profit_rule"] = round(paer(rule_plan, m.residents), 3)
        if r["triggered"]:
            before = m._profit1(plan)                    # same demand and rival as the market
            m.velogrid.fleet = r["new_plan"]
            g["equity_cost_eur"] = round(before - m._profit1(r["new_plan"]), 2)
            moved_to = {z: round(r["new_plan"][z] - plan[z], 1) for z in plan
                        if abs(r["new_plan"][z] - plan[z]) > 0.01}
            g["moves"] = moved_to
        m.guardrail = {"triggered": g["triggered"], "paer_before": g["paer_before"],
                       "equity_cost_eur": g["equity_cost_eur"]}

        # ---- 3. BRIEF (LLM) only when there is something to explain -------------
        reg = getattr(m, "regulator", None)
        escalated = bool(reg and reg.last_report and reg.last_report.get("escalate_to_partner"))
        brief = None
        if g["triggered"] or escalated:
            brief = self._brief(g, reg.last_report if escalated else None)
        g["llm_called"] = brief is not None
        g["brief"] = brief
        self.briefs.append(g)
        self.last_brief = g
        return g

    def guardrail_text(self, g: dict) -> str:
        moves = ", ".join(f"{z} {d:+.1f}" for z, d in g.get("moves", {}).items()) or "none"
        return (f"EXECUTIVE BRIEF REQUEST - round {g['round']}\n"
                f"GUARDRAIL (computed by tools):\n"
                f"threshold: {g['threshold']:.2f}\n"
                f"PAER of the Strategist's plan (paer_value): {g['paer_before']:.3f}\n"
                f"rule fired: {'YES' if g['triggered'] else 'NO'}\n"
                f"PAER after correction (paer_after): {g['paer_after']:.3f}\n"
                f"scooters moved central -> priority: {g['scooters_moved']:.1f} ({moves})\n"
                f"cost of equity this round (equity_cost_eur): {cost_words(g['equity_cost_eur'])}\n"
                f"PAER if the Strategist had used the plain profit rule (shift 0%): {g['paer_profit_rule']:.3f} -> "
                + ("the profit-optimal split ALREADY complies; the breach came from the Strategist's own "
                   "allocation, so NO positive shift is needed - just do not cut the priority zones.\n"
                   if g["paer_profit_rule"] >= g["threshold"] else
                   "even the profit-optimal split is below the threshold; a positive priority shift is needed.\n")
                + 
                f"STRATEGIST'S REASON: {self.model.velogrid.rationale or 'initial fleet (set before the season)'}")

    def _brief(self, g: dict, review: dict | None) -> dict | None:
        text = self.guardrail_text(g)
        text += ("\nREGULATOR'S LAST REVIEW: " + (f"verdict {review['verdict']}; {review.get('summary', '')} "
                 f"Challenge: {review.get('challenge', '')}" if review else "none (no escalation)"))
        expected = "An ExecutiveBrief JSON object."
        if self.backend == "crewai":
            from velogrid.crew import crew_json
            b = crew_json(self.agent, SYSTEM_PARTNER, text, ExecutiveBrief, expected,
                          max_tokens=250, log=self.llm_log)
        else:
            b = ask_json(self.llm, SYSTEM_PARTNER, text, ExecutiveBrief, max_tokens=250, log=self.llm_log)
        if b is None:
            return {"failed": True}
        out = b.model_dump()
        # consistency guard: facts from the tools win
        truth = {"decision": "approve_with_correction" if g["triggered"] else "approve",
                 "paer_value": g["paer_before"], "paer_after": g["paer_after"],
                 "equity_cost_eur": g["equity_cost_eur"]}
        errors = []
        for k, v in truth.items():
            wrong = out[k] != v if isinstance(v, str) else abs(out[k] - v) > max(0.01, 0.01 * abs(v))
            if wrong:
                errors.append(f"{k}: LLM {out[k]} vs tool {v}")
                out[k] = v
        out["number_errors"] = errors
        self.number_errors += len(errors)
        return out

    def note_for_strategist(self) -> str:
        """Added to the Strategist's PLAN prompt: the rule, and the last intervention."""
        txt = (f"\nPROTECTION RULE (Managing Partner): if your plan's PAER is below {self.threshold:.2f}, "
               f"scooters are moved from central to priority zones and the lost profit is charged to you.")
        g = self.last_brief
        if g and g["triggered"]:
            txt += (f"\nLAST ROUND (round {g['round']}) YOUR PLAN WAS CORRECTED: PAER {g['paer_before']:.2f} -> "
                    f"{g['paer_after']:.2f}, {g['scooters_moved']:.0f} scooters moved, "
                    f"cost of equity {cost_words(g['equity_cost_eur'])}.")
        if g and g.get("brief") and not g["brief"].get("failed"):
            txt += f"\nMANAGING PARTNER'S INSTRUCTION: {g['brief']['message_to_strategist']}"
        return txt