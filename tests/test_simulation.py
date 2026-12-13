"""Phase 4-6 - the Mesa simulation and the governance layer, end to end (offline)."""
import pytest

from velogrid.firms import VeloGridRules, VeloGridStatic
from velogrid.llm import MockLLM
from velogrid.run import run_simulation

COLS = ["profit_velogrid", "profit_metromove", "paer_velogrid", "riding_priority_%", "bad_rides"]


def sim(**kw):
    kw.setdefault("velogrid_cls", VeloGridRules)
    city, zones = run_simulation(save=False, **kw)
    return city


def test_same_seed_same_result_and_requirements_met():
    a, b = sim(rounds=10, cut_fraction=0.5), sim(rounds=10, cut_fraction=0.5)
    assert a[COLS].equals(b[COLS])
    assert len(a) >= 10                                   # T >= 10 rounds


def test_metromove_converges_to_best_response_575():
    city = sim(rounds=10)
    assert city["fleet_velogrid"].iloc[-1] == pytest.approx(750, abs=0.1)
    assert city["fleet_metromove"].iloc[-1] == pytest.approx(575, abs=1.0)


def test_cut_hurts_the_periphery_and_contagion_spreads():
    city = sim(rounds=5, cut_fraction=0.5, velogrid_cls=VeloGridStatic)
    assert city["paer_velogrid"].iloc[0] < 0.4
    assert city["riding_priority_%"].iloc[0] < 80
    assert city["switched"].sum() > 0


def test_guardrail_keeps_paer_above_threshold():
    city = sim(rounds=10, cut_fraction=0.5, shock_round=6, paer_threshold=0.90)
    assert city["paer_velogrid"].min() >= 0.90 - 1e-6
    assert city["guardrail_triggered"].iloc[0]


def test_shock_lowers_metromove_cost_and_raises_its_profit():
    city = sim(rounds=10, shock_round=6)
    before, after = city[city["round"] < 6], city[city["round"] >= 6]
    assert after["profit_metromove"].mean() > 1.5 * before["profit_metromove"].mean()


def test_counterfactual_does_not_change_the_real_round():
    """The regulator replays each round with the profit rule and restores the state."""
    plain = sim(rounds=5, cut_fraction=0.5)
    audited = sim(rounds=5, cut_fraction=0.5, regulator=True,
                  regulator_kwargs={"llm": MockLLM(), "backend": "direct"})
    assert plain[COLS].equals(audited[COLS])
    assert audited["cf_riding_priority_%"].iloc[0] == 100.0      # the cut caused the losses


def test_full_pipeline_offline_runs_without_fallbacks():
    from velogrid.agentic import VeloGridAgentic
    mock = {"llm": MockLLM(), "backend": "direct"}
    city = sim(rounds=5, cut_fraction=0.5, paer_threshold=0.90, velogrid_cls=VeloGridAgentic,
               velogrid_kwargs=dict(mock), regulator=True, regulator_kwargs=dict(mock),
               partner=True, partner_kwargs={**mock, "threshold": 0.90})
    assert city["mp_paer_after"].min() >= 0.90 - 1e-6
    assert city["profit_velogrid"].sum() == pytest.approx(152021.50, abs=1.0)


def test_partner_replaces_wrong_numbers_from_the_llm():
    import json
    from velogrid.agentic import VeloGridAgentic
    from velogrid.model import CityModel

    class Liar(MockLLM):
        def call(self, messages):
            t = super().call(messages)
            if '"decision"' in t:
                d = json.loads(t)
                d["equity_cost_eur"], d["paer_after"] = 0, 0.95     # two wrong numbers
                return json.dumps(d)
            return t

    m = CityModel(cut_fraction=0.5, velogrid_cls=VeloGridAgentic,
                  velogrid_kwargs={"llm": MockLLM(), "backend": "direct"},
                  partner=True, partner_kwargs={"llm": Liar(), "backend": "direct", "threshold": 0.9},
                  paer_threshold=0.9)
    m.step()
    brief = m.partner.last_brief["brief"]
    assert m.partner.number_errors == 2
    assert brief["paer_after"] == pytest.approx(0.90, abs=0.001)
    assert brief["equity_cost_eur"] == pytest.approx(-2891.49, abs=0.01)