"""
Project Aura baseline: 4-agent CrewAI advisory crew (class APL guide).

Usage:
    uv run python crew_pipeline.py                  # sequential, base scenario
    uv run python crew_pipeline.py --hierarchical   # manager-led topology
    uv run python crew_pipeline.py --shock          # subsidy & tighter cap shock

The final memo and run stats are saved in outputs/.
"""
import argparse
import json
import time
from pathlib import Path

from crewai import Agent, Crew, Process, Task

from llm_config import get_crew_llm
from schemas import MarketBrief, QuantitativeStrategy
from tools import cournot_equilibrium_solver, regulatory_and_retaliation_simulator

# ---------------------------------------------------------------------------
# Scenario dossiers (only the text changes between base and shock runs)
# ---------------------------------------------------------------------------
BASE_DOSSIER = """
VeloGrid Mobility is evaluating entry into Porto-North against incumbent MetroMove.
Econometric studies show linear inverse demand P = 140 - 0.05*(q1 + q2).
VeloGrid marginal cost c1 = 35 EUR/vehicle-month; MetroMove marginal cost c2 = 45 EUR/vehicle-month.
City Ordinance 2026-14 caps total shared vehicles at 1,400 units across both firms, and imposes a
mandatory 15% fare discount on any operator deploying more than 750 vehicles.
"""

SHOCK_UPDATE = """
BREAKING UPDATE: MetroMove has received a green-fleet municipal subsidy lowering its marginal
cost from c2 = 45 EUR to c2 = 22 EUR, and the city has tightened the combined fleet cap from
1,400 to 1,150 vehicles.
"""


def build_crew(hierarchical: bool) -> Crew:
    llm = get_crew_llm(temperature=0.2)

    # --- Agents --------------------------------------------------------------
    researcher = Agent(
        role="Urban Mobility Market Intelligence Analyst",
        goal="Extract exact economic parameters and municipal regulations from field dossiers.",
        backstory="Senior industrial organization researcher specializing in European transport "
                  "markets. If the dossier contains an update, the update overrides older values.",
        llm=llm, verbose=True, max_iter=5,
    )
    quant_strategist = Agent(
        role="Game-Theoretic Pricing & Fleet Strategist",
        goal="Compute exact Nash equilibrium fleet sizes and profits using deterministic solvers.",
        backstory="PhD economist trained in Cournot/Bertrand oligopoly models. "
                  "You never compute numbers manually: you always call your solver tool.",
        tools=[cournot_equilibrium_solver], llm=llm, verbose=True, max_iter=5,
    )
    risk_critic = Agent(
        role="Regulatory Compliance & Competitive Risk Auditor",
        goal="Stress-test proposed strategies against municipal fleet caps, social discounts, and price wars.",
        backstory="Former municipal transport regulator and adversarial red-team strategist. "
                  "You never trust a number you have not checked with your simulator tool.",
        tools=[regulatory_and_retaliation_simulator], llm=llm, verbose=True, max_iter=5,
    )
    managing_partner = Agent(
        role="Managing Partner, Strategic Advisory",
        goal="Synthesize economic modeling and risk audits into an executive board recommendation.",
        backstory="Veteran strategy consultant known for crisp, actionable, risk-adjusted memos.",
        llm=llm, verbose=True, max_iter=5,
    )

    # --- Tasks (explicit context = only the artifacts each agent needs) -------
    task_research = Task(
        description="Analyze the following dossier and extract all structured market parameters:\n{dossier}",
        expected_output="A structured MarketBrief containing exact demand, cost, and regulatory values.",
        agent=researcher,
        output_pydantic=MarketBrief,
    )
    task_quant = Task(
        description="Using the MarketBrief, you MUST call cournot_equilibrium_solver to determine the "
                    "unconstrained Nash equilibrium fleet and profit. Copy the solver numbers exactly.",
        expected_output="A structured QuantitativeStrategy with exact solver outputs.",
        agent=quant_strategist,
        context=[task_research],
        output_pydantic=QuantitativeStrategy,
    )
    task_critique = Task(
        description=(
            "Audit the QuantitativeStrategy against City Ordinance 2026-14 using "
            "regulatory_and_retaliation_simulator. Call it at least twice: once with the unconstrained "
            "Nash q1 and once with q1 equal to the discount threshold. Report which yields higher net profit."
        ),
        expected_output="A rigorous risk audit comparing unconstrained Cournot vs. cap-constrained "
                        "and threshold-aware strategies, with the exact simulator numbers.",
        agent=risk_critic,
        context=[task_research, task_quant],
    )
    task_memo = Task(
        description="Produce a final Board Entry Advisory Memo (max 400 words) with a clear "
                    "GO / CONDITIONAL GO / NO-GO decision, optimal fleet target, and key risks.",
        expected_output="Executive Markdown memo ready for VeloGrid's Board of Directors.",
        agent=managing_partner,
        context=[task_research, task_quant, task_critique],
    )

    agents = [researcher, quant_strategist, risk_critic, managing_partner]
    tasks = [task_research, task_quant, task_critique, task_memo]

    if hierarchical:
        return Crew(agents=agents, tasks=tasks, process=Process.hierarchical,
                    manager_llm=get_crew_llm(temperature=0.1), verbose=True,
                    max_rpm=20)  # stay under Groq free-tier limits
    return Crew(agents=agents, tasks=tasks, process=Process.sequential,
                verbose=True, max_rpm=20)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hierarchical", action="store_true", help="use the manager-led topology")
    parser.add_argument("--shock", action="store_true", help="inject the subsidy & cap shock")
    args = parser.parse_args()

    dossier = BASE_DOSSIER + (SHOCK_UPDATE if args.shock else "")
    topology = "hierarchical" if args.hierarchical else "sequential"
    scenario = "shock" if args.shock else "base"

    crew = build_crew(args.hierarchical)
    start = time.time()
    result = crew.kickoff(inputs={"dossier": dossier})
    elapsed = time.time() - start

    # --- Save outputs for the lab notebook / report --------------------------
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    tag = f"{topology}_{scenario}"
    (out_dir / f"memo_{tag}.md").write_text(result.raw, encoding="utf-8")

    stats = {
        "topology": topology,
        "scenario": scenario,
        "seconds": round(elapsed, 1),
        "token_usage": result.token_usage.model_dump() if result.token_usage else None,
        "task_outputs": [
            t.pydantic.model_dump() if t.pydantic else t.raw for t in result.tasks_output
        ],
    }
    (out_dir / f"stats_{tag}.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                               encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"FINAL MEMO ({topology}, {scenario}) — {elapsed:.0f}s")
    print("=" * 70)
    print(result.raw)
    print(f"\nSaved to outputs/memo_{tag}.md and outputs/stats_{tag}.json")


if __name__ == "__main__":
    main()