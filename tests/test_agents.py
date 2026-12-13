"""Phases 5-6 - agent tools and the guards that keep the LLMs honest."""
import json

import pytest

from velogrid.agentic import plan_fleet
from velogrid.config import PRIORITY_ZONES
from velogrid.market import city_equilibrium
from velogrid.regulator import paer
from velogrid.regulator_agent import RegulatorAgent
from velogrid.rules import best_allocation

Q2 = city_equilibrium().set_index("zone")["q2"].to_dict()


def zones():
    from velogrid.config import ZONES
    return ZONES


# ---- ACT tool -------------------------------------------------------------------------
def test_plan_fleet_zero_shift_is_the_profit_rule():
    a, b = plan_fleet(750, 0, Q2, zones()), best_allocation(Q2, 750)
    assert all(a[z] == pytest.approx(b[z]) for z in a)


@pytest.mark.parametrize("shift", [-30, 20, 40])
def test_plan_fleet_keeps_total_and_moves_scooters(shift):
    base, plan = best_allocation(Q2, 750), plan_fleet(750, shift, Q2, zones())
    assert sum(plan.values()) == pytest.approx(750)
    prio_base = sum(base[z] for z in PRIORITY_ZONES)
    prio_plan = sum(plan[z] for z in PRIORITY_ZONES)
    assert prio_plan == pytest.approx(prio_base * (1 + shift / 100), rel=1e-6)
    assert (paer(plan) > paer(base)) == (shift > 0)


# ---- Regulator: tool-judged differences (fix for AI log F20-F22) -----------------------
def facts(plan, cf, paer_plan=0.9, paer_cf=0.9):
    return {"plan": plan, "counterfactual": {**cf, "paer_velogrid": paer_cf}, "paer_velogrid": paer_plan}


def test_differences_label_better_and_worse_correctly():
    f = facts({"profit_velogrid": 30155, "bad_rides": 2, "lost_priority": 0, "switched_priority": 0},
              {"profit_velogrid": 30361, "bad_rides": 14, "lost_priority": 0, "switched_priority": 17},
              paer_plan=1.16, paer_cf=0.90)
    text, same = RegulatorAgent.differences(f)
    assert not same
    assert "profit: -206 EUR (WORSE" in text
    assert "bad rides: -12 (BETTER" in text            # the case the Strategist read backwards
    assert "switched: -17 (BETTER" in text


def test_differences_detect_plan_equal_to_profit_rule():
    same_vals = {"profit_velogrid": 30000, "bad_rides": 3, "lost_priority": 0, "switched_priority": 0}
    _, same = RegulatorAgent.differences(facts(same_vals, dict(same_vals)))
    assert same


def test_expectation_gap_is_explained_as_rival_reaction():
    f = {"expectation": {"expected": 32634.0, "realised": 30606.0, "rival_before": 516.0,
                         "rival_now": 569.0, "rival_effect": -2028.0, "guardrail_cost": 0.0}}
    text = RegulatorAgent.expectation_text(f)
    assert "516" in text and "569" in text and "NOT a planning" in text


# ---- CrewAI connection (skipped if CrewAI is not installed) ------------------------------
crew = pytest.importorskip("velogrid.crew")


def test_crewai_task_returns_pydantic_object():
    from velogrid.agentic import FleetDecision, SYSTEM_PLAN
    agent = crew.make_strategist(crew.CrewMockLLM())
    out = crew.crew_json(agent, SYSTEM_PLAN, "OPTION MENU ...", FleetDecision, "A FleetDecision.")
    assert isinstance(out, FleetDecision)


def test_crewai_bad_answer_costs_one_call_per_attempt():
    """F17: CrewAI's default converter re-asked the LLM 3 extra times per bad answer."""
    from velogrid.agentic import FleetDecision

    calls = []

    class Bad(crew.CrewMockLLM):
        def call(self, messages, *a, **k):
            calls.append(1)
            return "no JSON, sorry"

    agent = crew.make_strategist(Bad())
    log = []
    assert crew.crew_json(agent, "sys", "user", FleetDecision, "x", retries=2, log=log) is None
    assert len(calls) == 3 and len(log) == 3