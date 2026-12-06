"""
Phase 4.3 - Run one simulation and save all its data.

Examples (from the project root):
  uv run python -m velogrid.run
  uv run python -m velogrid.run --network radial --rounds 15 --seed 7
  uv run python -m velogrid.run --cut 0.5 --guardrail 0.90
  uv run python -m velogrid.run --shock-round 6 --cap-rule entrant_only
  uv run python -m velogrid.run --velogrid static --cut 0.5
  uv run python -m velogrid.run --velogrid agentic              (real LLM from .env)
  uv run python -m velogrid.run --velogrid agentic --llm mock   (offline test)
  uv run python -m velogrid.run --velogrid agentic --backend direct   (5.2 path, no CrewAI)
  uv run python -m velogrid.run --velogrid agentic --regulator --cut 0.5 --rounds 5   (6.1)
  uv run python -m velogrid.run --velogrid agentic --regulator --partner --cut 0.5 --rounds 5   (6.2)

Each run is saved in outputs/runs/<run name>/:
  city.csv    one row per round  (fleets, profits, PAER, riders, guardrail...)
  zones.csv   one row per round and zone (demand, scooters, price, waits, churn...)
  memory.json VeloGrid's memory: plan, expected vs realised profit, outcomes, lessons
  llm_log.json (agentic only) every LLM call: raw answer, valid or not, time, retries
  params.json the settings used, so every result can be reproduced
"""
import argparse
import json
from pathlib import Path

from velogrid.config import PAER_DEFAULT, ROUNDS, SEED
from velogrid.agentic import VeloGridAgentic
from velogrid.firms import VeloGridRules, VeloGridStatic
from velogrid.llm import MockLLM
from velogrid.model import CityModel

VELOGRID_TYPES = {"rules": VeloGridRules, "static": VeloGridStatic, "agentic": VeloGridAgentic}


def run_simulation(network: str = "small_world", rounds: int = ROUNDS, seed: int = SEED,
                   cut_fraction: float = 0.0, shock_round: int | None = None,
                   paer_threshold: float | None = None, cap_rule: str = "proportional",
                   name: str | None = None, out_dir: str = "outputs/runs",
                   save: bool = True, **model_kwargs):
    """Run one simulation; return (city, zones) tables and save them if asked."""
    model = CityModel(network=network, seed=seed, cut_fraction=cut_fraction,
                      shock_round=shock_round, paer_threshold=paer_threshold,
                      cap_rule=cap_rule, total_rounds=rounds, **model_kwargs)
    for r in range(rounds):
        model.step()
        if hasattr(model.velogrid, "llm_log"):
            print(f"  round {r + 1}/{rounds} done: {model.velogrid.rationale[:90]}", flush=True)
    city, zones = model.results()

    if save:
        vg = model.params["velogrid"].replace("VeloGrid", "").lower()
        name = name or (f"{network}_{vg}_seed{seed}_cut{cut_fraction}"
                        f"_shock{shock_round}_guard{paer_threshold}_{cap_rule}"
                        + ("_reg" if model.regulator is not None else "")
                        + ("_mp" if model.partner is not None else ""))
        folder = Path(out_dir) / name
        folder.mkdir(parents=True, exist_ok=True)
        city.to_csv(folder / "city.csv", index=False)
        zones.to_csv(folder / "zones.csv", index=False)
        model.velogrid.memory.to_json(folder / "memory.json")
        if model.partner is not None:
            mp = model.partner
            (folder / "partner.json").write_text(json.dumps(mp.briefs, indent=2, ensure_ascii=False,
                                                            default=str), encoding="utf-8")
            (folder / "partner_llm_log.json").write_text(json.dumps(mp.llm_log, indent=2,
                                                                    ensure_ascii=False), encoding="utf-8")
            fired = [g["round"] for g in mp.briefs if g["triggered"]]
            cost = sum(g["equity_cost_eur"] for g in mp.briefs)
            print(f"Managing Partner: rule fired in rounds {fired}; total cost of equity "
                  f"{cost:,.2f} EUR; {len(mp.llm_log)} LLM calls; number errors corrected "
                  f"{mp.number_errors}")
        if model.regulator is not None:
            reg = model.regulator
            (folder / "regulator.json").write_text(json.dumps(reg.reports, indent=2, ensure_ascii=False,
                                                              default=str), encoding="utf-8")
            (folder / "regulator_llm_log.json").write_text(json.dumps(reg.llm_log, indent=2,
                                                                      ensure_ascii=False), encoding="utf-8")
            ok = sum(e.get("valid", False) for e in reg.llm_log)
            print(f"Regulator: {len(reg.llm_log)} LLM calls, {ok} valid; verdicts "
                  f"{[r['verdict'] for r in reg.reports]}; escalations "
                  f"{sum(r['escalate_to_partner'] for r in reg.reports)}; "
                  f"LLM overridden {reg.overrides}x")
        if hasattr(model.velogrid, "llm_log"):
            log = model.velogrid.llm_log
            (folder / "llm_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
            ok = sum(e.get("valid", False) for e in log)
            print(f"LLM: {len(log)} calls, {ok} valid JSON ({100 * ok / max(1, len(log)):.0f}%), "
                  f"{model.velogrid.fallbacks} fallbacks to the profit rule")
        (folder / "params.json").write_text(json.dumps({**model.params, "rounds": rounds},
                                                       indent=2))
        print(f"Saved {folder}/  (city.csv, zones.csv, memory.json, params.json)")
    return city, zones


def main() -> None:
    p = argparse.ArgumentParser(description="Run one VeloGrid vs MetroMove simulation.")
    p.add_argument("--network", choices=["small_world", "radial"], default="small_world")
    p.add_argument("--rounds", type=int, default=ROUNDS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--cut", type=float, default=0.0,
                   help="share of priority-zone scooters moved to the centre in round 1")
    p.add_argument("--shock-round", type=int, default=None,
                   help="round when MetroMove's cost drops to 22 and the cap to 1,150")
    p.add_argument("--guardrail", type=float, default=None,
                   help="PAER threshold for the equity guardrail (e.g. 0.90); off if omitted")
    p.add_argument("--cap-rule", choices=["proportional", "entrant_only"], default="proportional")
    p.add_argument("--velogrid", choices=list(VELOGRID_TYPES), default="rules",
                   help="rules = profit rule each round; static = keeps its first fleet")
    p.add_argument("--llm", choices=["groq", "mock"], default="groq",
                   help="agentic only: real LLM from .env, or an offline mock for testing")
    p.add_argument("--agent-info", choices=["v1", "v2"], default="v2",
                   help="agentic only: v1 = profit-only menu; v2 = adds service risk (default)")
    p.add_argument("--backend", choices=["crewai", "direct"], default="crewai",
                   help="agentic only: crewai = Agent/Task/Crew with Pydantic output (5.3); "
                        "direct = plain llm.call (5.2)")
    p.add_argument("--partner", action="store_true",
                   help="Phase 6.2: Managing Partner applies the protection rule "
                        "(threshold = --guardrail, default 0.90) and writes executive briefs")
    p.add_argument("--regulator", action="store_true",
                   help="Phase 6.1: add the Regulator (audit + counterfactual + LLM critic)")
    p.add_argument("--name", default=None, help="folder name for the results")
    a = p.parse_args()
    llm_kw = {"llm": MockLLM()} if a.llm == "mock" else {}
    if a.partner and a.guardrail is None:
        a.guardrail = PAER_DEFAULT

    city, _ = run_simulation(a.network, a.rounds, a.seed, a.cut, a.shock_round,
                             a.guardrail, a.cap_rule, a.name,
                             velogrid_cls=VELOGRID_TYPES[a.velogrid],
                             velogrid_kwargs=None if a.velogrid != "agentic" else
                             {"info": a.agent_info, "backend": a.backend, **llm_kw},
                             regulator=a.regulator, partner=a.partner,
                             partner_kwargs={"backend": a.backend, **llm_kw, "threshold": a.guardrail},
                             regulator_kwargs={"backend": a.backend, **llm_kw,
                                               **({"threshold": a.guardrail} if a.guardrail else {})})
    cols = ["round", "fleet_velogrid", "fleet_metromove", "profit_velogrid",
            "profit_metromove", "paer_velogrid", "paer_market", "riding_%",
            "riding_priority_%", "consumer_surplus", "guardrail_triggered", "cap_binding"]
    if a.partner:
        cols += ["mp_paer_plan", "mp_scooters_moved", "equity_cost_eur"]
    if a.regulator:
        cols += ["reg_verdict", "reg_escalate", "reg_claim_supported", "cf_profit_velogrid",
                 "cf_riding_priority_%"]
    print(city[cols].to_string(index=False))


if __name__ == "__main__":
    main()