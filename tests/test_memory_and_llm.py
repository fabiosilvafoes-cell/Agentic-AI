"""Phase 5.1 memory and the LLM safety net (no real API calls)."""
import json

import pytest
from pydantic import ValidationError

from velogrid.agentic import FleetDecision, Reflection
from velogrid.llm import MockLLM, ask_json, extract_json
from velogrid.memory import AgentMemory


# ---- memory ------------------------------------------------------------------------
def test_memory_stores_plan_outcome_and_lesson():
    m = AgentMemory()
    m.add_plan(1, {"Trindade": 100, "Campanha": 50}, expected_profit=1000.0, rationale="x")
    m.add_outcome(1, realised_profit=900.0, paer=0.8)
    m.add_lesson(1, "[bad] lesson")
    r = m.get(1)
    assert r.fleet_total == 150 and r.realised_profit == 900.0 and r.lesson == "[bad] lesson"
    assert r.profit_error_pct == pytest.approx(-10.0)


def test_recall_is_compact_and_limited_to_k_rounds():
    m = AgentMemory()
    assert "first decision" in m.recall()
    for r in range(1, 6):
        m.add_plan(r, {"Trindade": 100}, expected_profit=1000.0)
        m.add_outcome(r, realised_profit=1000.0)
    text = m.recall(k=3)
    assert "R3" in text or "round 3" in text.lower()
    assert len(text) < 1500
    with pytest.raises(KeyError):
        m.get(99)


# ---- JSON extraction ------------------------------------------------------------------
def test_extract_json_handles_think_tags_and_fences():
    raw = '<think>let me think {"no": 1}</think>\nSure!\n```json\n{"a": 1, "b": [2]}\n```'
    assert extract_json(raw) == {"a": 1, "b": [2]}


def test_extract_json_raises_without_json():
    with pytest.raises(ValueError):
        extract_json("no json here")


# ---- Pydantic contracts -----------------------------------------------------------------
def test_fleet_decision_rejects_out_of_range_values():
    FleetDecision(total_fleet=750, priority_shift_pct=20, rationale="ok", expected_risk="low")
    with pytest.raises(ValidationError):
        FleetDecision(total_fleet=900, priority_shift_pct=0, rationale="x", expected_risk="")
    with pytest.raises(ValidationError):
        FleetDecision(total_fleet=750, priority_shift_pct=60, rationale="x", expected_risk="")


def test_reflection_only_accepts_known_labels():
    with pytest.raises(ValidationError):
        Reflection(assessment="excellent", cause="x", lesson="y", adjust_next="keep")


# ---- ask_json: retry, then give up ------------------------------------------------------
class Scripted:
    """Fake LLM that returns the given answers in order."""
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def call(self, messages):
        self.calls += 1
        return self.answers.pop(0)


GOOD = json.dumps({"total_fleet": 750, "priority_shift_pct": 0, "rationale": "ok", "expected_risk": "low"})


def test_ask_json_retries_after_invalid_answer():
    llm, log = Scripted(["I think 750 is good", GOOD]), []
    d = ask_json(llm, "sys", "user", FleetDecision, log=log)
    assert d.total_fleet == 750 and llm.calls == 2
    assert [e["valid"] for e in log] == [False, True]


def test_ask_json_returns_none_after_all_retries():
    bad = json.dumps({"total_fleet": 2000, "priority_shift_pct": 0, "rationale": "x", "expected_risk": ""})
    llm, log = Scripted([bad] * 3), []
    assert ask_json(llm, "sys", "user", FleetDecision, retries=2, log=log) is None
    assert llm.calls == 3 and not any(e["valid"] for e in log)


def test_mock_llm_answers_valid_json():
    text = MockLLM().call([{"role": "user", "content": "plan"}])
    FleetDecision(**extract_json(text))