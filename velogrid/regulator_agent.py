"""
Phase 6.1 - The Regulator Agent: an independent critic of the market and of VeloGrid.

Why: in Phase 5 the Strategist judged its own decisions and often rationalised them
(AI log F16, F18). The course warns that a single LLM agent needs a STRUCTURALLY
INDEPENDENT critic. The Regulator is that critic.

Each round, AFTER the market and the commuters have played:

  1. AUDIT (deterministic tools - the facts, the LLM cannot change them)
     * market power : HHI per zone (dominance above 6,250)          -> regulator.hhi_by_zone
     * predatory    : price below own cost in a hub zone             -> regulator.predatory_pricing
     * coverage     : PAER of VeloGrid and of the market vs threshold -> regulator.paer
     * city rules   : was the fleet cap binding?
     * COUNTERFACTUAL: the same round replayed with the PROFIT RULE (same rival, same
       random draws), so a claim such as "my shift retained the residents" can be tested
                                                                   -> CityModel.play_counterfactual
     verdict (Python): "violation" if dominance or predatory pricing,
                       "warning"   if PAER < threshold,
                       "compliant" otherwise

  2. REVIEW (LLM critic, CrewAI Agent "City Regulator", output_pydantic=RegulatorReview)
     explains the audit in plain words, tests the Strategist's claim against the
     counterfactual, recommends one action and says whether to escalate to the
     Managing Partner (Phase 6.2).

  3. CONSISTENCY GUARD (Python): the LLM may not soften the facts. If the verdict is
     "violation" or "warning", the case is escalated even if the LLM said no; if the
     plan IS the profit rule, there is nothing to test and claim_supported = "unclear"
     (both counted in `overrides`, evidence for the AI log).
     The plan-vs-counterfactual DIFFERENCES are judged (better/worse) by Python and
     given to both LLMs, because the Strategist read "14 vs 2 bad rides" backwards.
     The gap between expected and realised profit is decomposed by tools (MetroMove's
     reaction + guardrail cost), because both LLMs called it a "planning error".

The review is stored in `reports` and shown to the Strategist's reflection, so the
Strategist has to answer an independent critic instead of grading itself.
"""
from typing import Literal

from pydantic import BaseModel, Field

from velogrid.config import PAER_DEFAULT
from velogrid.llm import MockLLM, ask_json, get_llm
from velogrid.regulator import hhi_by_zone, paer, predatory_pricing


class RegulatorReview(BaseModel):
    summary: str = Field(..., max_length=400)
    claim_tested: str = Field(..., max_length=250)
    claim_supported: Literal["yes", "no", "unclear"]
    challenge: str = Field(..., max_length=400)
    recommendation: Literal["no_action", "restore_priority_coverage", "reduce_priority_overshoot",
                            "investigate_market_power", "stop_below_cost_pricing"]
    escalate_to_partner: bool


SYSTEM_REGULATOR = """You are the independent City Regulator of Porto's e-scooter market (VeloGrid vs MetroMove).
You did NOT make the decisions you review. Your job is to find problems, not to agree.
The AUDIT and the COUNTERFACTUAL were computed by deterministic tools: treat them as facts, never recompute or contradict them.
1. summary: state the compliance findings in plain words (market power, below-cost pricing, coverage of priority zones).
2. claim_tested / claim_supported: take VeloGrid's stated reason for this round and test it against the COUNTERFACTUAL (what the profit rule would have produced in the same round). If the outcome would have been the same without VeloGrid's choice, the claim is NOT supported.
3. challenge: one sentence the Strategist must answer, citing numbers from the tables.
4. recommendation and escalate_to_partner (escalate if there is a violation, coverage below threshold, or a misleading claim).
Answer with ONLY one JSON object:
{"summary": "max 40 words", "claim_tested": "max 25 words", "claim_supported": "yes|no|unclear", "challenge": "max 40 words", "recommendation": "no_action|restore_priority_coverage|reduce_priority_overshoot|investigate_market_power|stop_below_cost_pricing", "escalate_to_partner": true|false}"""


class RegulatorAgent:
    """Deterministic audit + LLM critic. One per simulation (not a Mesa agent)."""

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
                self.llm, role="City Regulator",
                goal="Protect competition and fair access to scooters in every zone of Porto",
                backstory=("You supervise Porto's e-scooter market. You are independent of "
                           "the operators and sceptical of their explanations. You never do "
                           "arithmetic: you use the audit tables. You answer only with JSON."))
        self.llm_log: list[dict] = []
        self.reports: list[dict] = []
        self.overrides = 0
        self.last_report: dict | None = None

    # ---- 1. AUDIT: deterministic facts ------------------------------------------
    def audit(self, df) -> dict:
        m = self.model
        q1, q2 = m.on_street["VeloGrid"], m.on_street["MetroMove"]
        hhi = hhi_by_zone(q1, q2)
        pred = predatory_pricing(df.reset_index(), m.transit, c2=m.metromove.cost)
        market = {z: q1[z] + q2[z] for z in q1}
        flagged = pred[pred["predatory1"] | pred["predatory2"]]
        last = m.city_history[-1]
        facts = {
            "round": m.steps,
            "hhi_max": int(hhi["hhi"].max()),
            "hhi_max_zone": hhi.loc[hhi["hhi"].idxmax(), "zone"],
            "zones_dominated": hhi.loc[hhi["dominance"], "zone"].tolist(),
            "predatory": [f"{r.zone} ({'VeloGrid' if r.predatory1 else 'MetroMove'})"
                          for r in flagged.itertuples()],
            "paer_velogrid": round(paer(q1, m.residents), 3),
            "paer_market": round(paer(market, m.residents), 3),
            "threshold": self.threshold,
            "cap_binding": bool(last["cap_binding"]),
            "plan": {"profit_velogrid": last["profit_velogrid"],
                     "riding_priority_%": last["riding_priority_%"],
                     "bad_rides": last["bad_rides"]},
            "counterfactual": m.counterfactual,
        }
        prio = [r for r in m.zone_history if r["round"] == m.steps and r["priority"]]
        facts["plan"]["lost_priority"] = sum(r["not_riding"] for r in prio)
        facts["plan"]["switched_priority"] = sum(r["switched"] for r in prio)
        # expectation gap, decomposed by tools: expected profit assumed MetroMove would keep
        # last round's fleet; demand and the plan do not change within a round, so
        # gap = MetroMove's reaction + guardrail cost (exact)
        try:
            expected = m.velogrid.memory.get(m.steps).expected_profit
        except (KeyError, AttributeError):
            expected = None
        if expected is not None:
            realised, g_cost = last["profit_velogrid"], last["equity_cost_eur"]
            facts["expectation"] = {
                "expected": round(expected, 2), "realised": realised,
                "rival_before": round(sum(m.last_fleets["MetroMove"].values()), 1),
                "rival_now": round(sum(m.metromove.fleet.values()), 1),
                "rival_effect": round(realised + g_cost - expected, 2),
                "guardrail_cost": g_cost}
        if facts["zones_dominated"] or facts["predatory"]:
            facts["verdict"] = "violation"
        elif facts["paer_velogrid"] < self.threshold:
            facts["verdict"] = "warning"
        else:
            facts["verdict"] = "compliant"
        return facts

    @staticmethod
    def differences(f: dict) -> tuple[str, bool]:
        """Plan minus profit rule, with the direction already judged by Python, so the
        LLMs never compare numbers themselves (Groq run: '14 vs 2' was read backwards).
        Returns (text, plan_is_profit_rule)."""
        p, cf = f["plan"], f["counterfactual"]
        items = [("profit", p["profit_velogrid"] - cf["profit_velogrid"], "EUR", True),
                 ("PAER", f["paer_velogrid"] - cf["paer_velogrid"], "", True),
                 ("bad rides", p["bad_rides"] - cf["bad_rides"], "", False),
                 ("priority residents not riding", p["lost_priority"] - cf["lost_priority"], "", False),
                 ("priority residents who switched", p["switched_priority"] - cf["switched_priority"], "", False)]
        same = all(abs(d) < 0.005 for _, d, _, _ in items)
        parts = []
        for name, d, unit, higher_is_better in items:
            if abs(d) < 0.005:
                parts.append(f"{name}: same")
                continue
            better = (d > 0) == higher_is_better
            num = f"{d:+,.0f}" if unit == "EUR" else (f"{d:+.2f}" if name == "PAER" else f"{d:+.0f}")
            parts.append(f"{name}: {num}{' ' + unit if unit else ''} ({'BETTER' if better else 'WORSE'} than profit rule)")
        return "; ".join(parts), same

    @staticmethod
    def expectation_text(f: dict) -> str:
        e = f.get("expectation")
        if not e or abs(e["realised"] - e["expected"]) < 1:
            return ""
        txt = (f"\nWHY REALISED PROFIT ({e['realised']:,.0f}) DIFFERED FROM VELOGRID'S EXPECTATION "
               f"({e['expected']:,.0f}), computed by tools: the expectation assumed MetroMove keeps "
               f"{e['rival_before']:,.0f} scooters; it moved to {e['rival_now']:,.0f}, which explains "
               f"{e['rival_effect']:+,.0f} EUR")
        if e["guardrail_cost"]:
            txt += f"; the equity guardrail explains {-e['guardrail_cost']:+,.0f} EUR"
        return txt + ". It is NOT a planning or calculation error."

    def audit_text(self, f: dict) -> str:
        cf, p = f["counterfactual"], f["plan"]
        rationale = getattr(self.model.velogrid, "rationale", "") or "initial fleet (set before the season)"
        lessons = self.model.velogrid.memory.lessons(1) if hasattr(self.model.velogrid, "memory") else ""
        return (
            f"CITY AUDIT - round {f['round']} (computed by tools)\n"
            f"market power: highest HHI {f['hhi_max']} in {f['hhi_max_zone']}; "
            f"zones above 6,250: {', '.join(f['zones_dominated']) or 'none'}\n"
            f"below-cost pricing in hub zones: {', '.join(f['predatory']) or 'none'}\n"
            f"coverage: {'WARNING' if f['paer_velogrid'] < f['threshold'] else 'OK'} - "
            f"PAER VeloGrid {f['paer_velogrid']:.2f}, market {f['paer_market']:.2f}, "
            f"threshold {f['threshold']:.2f}\n"
            f"fleet cap binding: {'yes' if f['cap_binding'] else 'no'}\n"
            f"verdict (rules): {f['verdict'].upper()}\n\n"
            f"VELOGRID'S STATED REASON THIS ROUND: {rationale}\n"
            f"VELOGRID'S LAST LESSON: {lessons or 'none yet'}\n\n"
            f"COUNTERFACTUAL - same round, same rival, if VeloGrid had used the profit rule:\n"
            f"profit: plan {p['profit_velogrid']:,.0f} EUR vs profit rule {cf['profit_velogrid']:,.0f} EUR\n"
            f"PAER: plan {f['paer_velogrid']:.2f} vs profit rule {cf['paer_velogrid']:.2f}\n"
            f"riders in priority zones: plan {p['riding_priority_%']}% vs profit rule {cf['riding_priority_%']}%\n"
            f"priority residents not riding: plan {p['lost_priority']} vs profit rule {cf['lost_priority']}\n"
            f"bad rides: plan {p['bad_rides']} vs profit rule {cf['bad_rides']}\n"
            f"DIFFERENCE, plan minus profit rule (judged by tools): {self.differences(f)[0]}"
            + ("\nVeloGrid's plan IS the profit rule this round: there is no causal claim to test; "
               "answer claim_supported \"unclear\"." if self.differences(f)[1] else "")
            + self.expectation_text(f))

    # ---- 2 + 3. REVIEW and consistency guard ---------------------------------------
    def review(self, round_: int, df) -> dict:
        facts = self.audit(df)
        text = self.audit_text(facts)
        expected = "A RegulatorReview JSON object."
        if self.backend == "crewai":
            from velogrid.crew import crew_json
            rev = crew_json(self.agent, SYSTEM_REGULATOR, text, RegulatorReview, expected,
                            max_tokens=250, log=self.llm_log)
        else:
            rev = ask_json(self.llm, SYSTEM_REGULATOR, text, RegulatorReview,
                           max_tokens=250, log=self.llm_log)
        report = {"round": round_, **{k: v for k, v in facts.items() if k != "round"}}
        if rev is None:
            report.update(review_failed=True, escalate_to_partner=facts["verdict"] != "compliant")
        else:
            report.update(rev.model_dump(), review_failed=False)
            if self.differences(facts)[1] and rev.claim_supported != "unclear":
                report["claim_supported"] = "unclear"         # nothing to test
                report["override_claim"] = f"LLM said {rev.claim_supported}; plan = profit rule"
                self.overrides += 1
            if facts["verdict"] != "compliant" and not rev.escalate_to_partner:
                report["escalate_to_partner"] = True          # facts beat the LLM
                report["override"] = "escalated: verdict is " + facts["verdict"]
                self.overrides += 1
        self.reports.append(report)
        self.last_report = report
        # columns for city.csv
        self.model.city_history[-1].update({
            "reg_verdict": facts["verdict"], "reg_hhi_max": facts["hhi_max"],
            "reg_escalate": report["escalate_to_partner"],
            "reg_claim_supported": report.get("claim_supported"),
            "cf_profit_velogrid": facts["counterfactual"]["profit_velogrid"],
            "cf_paer_velogrid": facts["counterfactual"]["paer_velogrid"],
            "cf_riding_priority_%": facts["counterfactual"]["riding_priority_%"]})
        return report

    def note_for_strategist(self) -> str:
        """Text added to the Strategist's reflection prompt."""
        r = self.last_report
        if r is None:
            return ""
        cf = r["counterfactual"]
        return (f"\nREGULATOR (independent critic): verdict {r['verdict']}. "
                f"{r.get('summary', '')} Your claim supported: {r.get('claim_supported', 'n/a')}. "
                f"Challenge: {r.get('challenge', '')}\n"
                f"COUNTERFACTUAL (profit rule, same round): profit {cf['profit_velogrid']:,.0f} EUR, "
                f"PAER {cf['paer_velogrid']:.2f}, priority residents not riding {cf['lost_priority']}, "
                f"bad rides {cf['bad_rides']}.\n"
                f"DIFFERENCE, your plan minus profit rule (judged by tools): {self.differences(r)[0]}"
                + self.expectation_text(r))