# VeloGrid vs MetroMove: Agentic AI with ABM, LLMs and Social Networks

Agentic AI, Project 2 (FEP, University of Porto)

Team: Doris Vila, Fábio Silva, Inês Mota Costa, Maura Soares, Nguyen Thu and Soraia Alves

This repository contains the code for our project, together with the test suite and the notebook `AI_Usage_Reflection.ipynb`. The written report and the presentation slides were submitted separately.

## What the project is about

In class we worked with Project Aura, a Cournot duopoly between two e-scooter operators, VeloGrid and MetroMove, solved by a crew of four CrewAI agents. We took that baseline and turned it into an agent-based model of Porto.

Instead of one market for the whole city, the market is solved separately in each of 10 zones, which are connected by a transit network built with NetworkX. On top of that we added 500 commuters (Mesa agents) who ride, switch operator or give up riding, partly because of what their friends experience. VeloGrid is our company, and its fleet strategy is decided each round by an LLM agent that has a memory and follows an Observe, Recall, Plan, Act, Reflect, Update loop. Finally, a governance layer keeps an eye on that agent. A Regulator checks market concentration, predatory pricing and coverage, and a Managing Partner enforces a protection rule linked to SDG 10 and SDG 11.2, which we measure with our own indicator, PAER.

One principle guided the whole design: the LLMs make decisions, but the numbers always come from Python. Prices, profits, PAER, HHI and counterfactuals are all computed by deterministic tools. The LLMs choose strategy parameters, explain their reasoning and judge evidence. When an LLM states something that contradicts a tool, the tool's value is used and the correction is logged.

## Contents

1. [Getting started](#1-getting-started)
2. [How the repository is organised](#2-how-the-repository-is-organised)
3. [The model](#3-the-model)
4. [Reproducing the results](#4-reproducing-the-results)
5. [Main results](#5-main-results)
6. [Project requirements](#6-project-requirements)
7. [Tests](#7-tests)
8. [Use of AI](#8-use-of-ai)
9. [Limitations](#9-limitations)

## 1. Getting started

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and a free API key from [Groq](https://console.groq.com). The key is only used for the runs with an LLM. Everything else works offline.

```powershell
# Install uv (Windows PowerShell). On Mac/Linux: curl -LsSf https://astral.sh/uv/install.sh | sh
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Clone the repository and install the dependencies
git clone https://github.com/fabiosilvafoes-cell/Agentic-AI.git
cd Agentic-AI
uv sync

# Create your .env from the template and paste your Groq key into LLM_API_KEY
copy .env.example .env

# Check the LLM connection, then run the tests (offline, about 20 seconds)
uv run python check_groq.py
uv run pytest
```

The `.env` file should look like this:

```
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=<your key>
LLM_MODEL=qwen/qwen3.8-27b
```

A few practical notes. The `.env` file is listed in `.gitignore` and should never be committed, and each of us used our own key. If CrewAI asks whether you want to share the execution trace, answer N (our code also turns tracing off). If you don't have a key, every LLM command accepts `--llm mock`, a deterministic fake LLM we wrote for testing. It shows how the pipeline works, but not how a real model behaves.

## 2. How the repository is organised

```
Agentic-AI/
├── README.md
├── AI_Usage_Reflection.ipynb     our AI usage log: prompts, failures F1-F24, observation O1
├── check_groq.py                 quick test of the LLM connection
├── .env.example                  template for .env
├── pyproject.toml, uv.lock       dependencies
├── pytest.ini                    test settings
│
├── 4 LLM Pipeline/               the class baseline (Project Aura), reproduced on Groq
│   ├── crew_pipeline.py          4-agent crew (sequential, --hierarchical, --shock)
│   ├── llm_config.py, schemas.py, tools.py
│   └── outputs/                  memos and statistics of the 3 baseline runs
│
├── velogrid/                     our model
│   ├── config.py                 all parameters in one place
│   ├── network.py                radial and small-world transit networks, SNA metrics
│   ├── market.py                 Cournot equilibrium zone by zone
│   ├── rules.py                  fleet cap, 15% discount, best split of 750 scooters
│   ├── regulator.py              Regulator tools: HHI, predatory pricing, PAER, rebalancing
│   ├── commuters.py              commuter agents and their social network
│   ├── firms.py                  MetroMove and the rule-based versions of VeloGrid
│   ├── model.py                  the simulation loop, shock, guardrail, counterfactual
│   ├── run.py                    command line for a single simulation
│   ├── memory.py                 the agent's memory
│   ├── llm.py                    Groq connection, rate limiter, retries, MockLLM
│   ├── agentic.py                the LLM Strategist and its loop
│   ├── crew.py                   the same loop through CrewAI with Pydantic outputs
│   ├── regulator_agent.py        the Regulator agent
│   ├── partner.py                the Managing Partner and the protection rule
│   ├── exp_topology.py           experiment: radial vs small-world
│   ├── exp_consistency.py        experiment: 3 identical LLM runs
│   ├── exp_shock.py              experiment: subsidy to MetroMove
│   ├── make_figures.py           threshold sweep and the final figure pack
│   └── plot_*.py                 figures for the earlier phases
│
├── tests/                        49 pytest tests, no API calls
│
└── outputs/
    ├── network_metrics.csv, zone_metrics_*.csv
    ├── runs/                     one folder per simulation
    ├── experiments/              tables from the experiments
    └── figures/final/            the 21 report figures, with INDEX.md
```

Each simulation writes a folder in `outputs/runs/<name>/` with these files:

| File | What it contains |
|---|---|
| `city.csv` | one row per round: fleets, profits, consumer surplus, PAER, riders, bad rides, switches, regulator verdict, counterfactual |
| `zones.csv` | one row per zone and round: scooters, prices, HHI, riders, waiting time |
| `memory.json` | the Strategist's plans, expected vs actual profit, reasoning and lessons |
| `llm_log.json`, `regulator_llm_log.json`, `partner_llm_log.json` | every LLM call with the raw answer, whether it was valid, tokens and waiting time |
| `regulator.json`, `partner.json` | the Regulator's audits and the Managing Partner's corrections and briefs |
| `params.json` | the settings used in the run |

We kept the following Groq runs as evidence. All of them use `qwen/qwen3.8-27b`, the small-world network and seed 42.

| Folder | What it shows |
|---|---|
| `groq_test` | first run of the LLM agent, no disruption: 5 out of 5 valid decisions |
| `groq_cut` | first version of the Strategist after a 50% cut in the periphery |
| `groq_cut_v2` | second version, with a bug in our service-risk tool (F14 in the AI log) |
| `groq_cut_v2b` | same version with the bug fixed, showing confirmation bias in its reflections (F16) |
| `groq_crewai` | the loop running through CrewAI, where the agent got a cause backwards (F18) |
| `groq_regulator` | first version of the Regulator (F20 to F22) |
| `groq_regulator_v2` | improved Regulator, after which the lessons were correct |
| `groq_partner` | the full system: Strategist, Regulator and Managing Partner |
| `consistency_small_world_run1-3` | three identical 10-round runs of the full system |

## 3. The model

### City and market

The city has 10 zones of Porto: Trindade, Aliados, Boavista, Asprela, Campanhã, Matosinhos, Bonfim, Maia, Aldoar and Rio Tinto. Each one is classified as central, intermediate or peripheral, and has its own demand level and coordinates. We treat Campanhã, Aldoar and Rio Tinto as the equity-priority zones, and Trindade, Aliados and Boavista as the central reference.

We built two transit networks. The radial one is a star centred on Trindade with 9 links. The small-world one is a geographic mesh with some rewiring, 22 links and a clustering coefficient of 0.37, and it brings the average trip down from 28.8 to 23.4 minutes.

In each zone the two firms compete à la Cournot, with price P = a − 0.5(q1 + q2) and marginal costs of 35 € for VeloGrid and 45 € for MetroMove. Adding up the zones gives the same totals as the class model (766.67 and 566.67 scooters).

The city also has two rules. The total fleet is capped at 1,400 scooters, and if the firms ask for more, both are cut proportionally. Any operator with more than 750 scooters on the street has to give a 15% price discount. Under these rules, VeloGrid's best choice is to put exactly 750 scooters on the street, split across zones in the way that maximises profit (we solved this with Lagrange multipliers).

### Commuters and the social network

There are 500 commuters, spread across zones in proportion to demand. In every round each commuter rides with one of the operators and can have a bad ride, which means waiting more than 10 minutes or facing a price above what they are willing to pay. After that they may switch operator if enough of their friends complain, stop riding if both operators let them down, or come back if their friends are happy again.

Friendships follow a Watts–Strogatz network (k = 6, p = 0.1), and each commuter has their own tolerance, between 20% and 50%. When people stop riding, demand in their zone goes down. Scooters in nearby zones partly count as available (a 10% spill-over weighted by travel time), and this is how the shape of the transit network ends up affecting service quality.

### The agents

| Agent | How it works | What it does |
|---|---|---|
| Strategist (VeloGrid) | LLM, as a CrewAI agent | Each round it picks the total fleet (0 to 800) and how much to shift towards the periphery (−50% to +50%), from a menu of options whose profit, PAER, discount and expected bad rides are computed by tools. Afterwards it reflects on what happened and writes a lesson. |
| MetroMove | fixed rule | moves halfway towards its best response to VeloGrid's previous fleet |
| Regulator | tools plus an LLM critic | checks HHI (dominance above 6,250), pricing below cost in hub zones, and PAER. It also replays the round as if VeloGrid had used the profit rule, tests the reason the Strategist gave, challenges it and can escalate to the Partner. |
| Managing Partner | tools plus an LLM | applies the protection rule: if the plan's PAER is below the threshold (0.90 by default), scooters are moved from central to priority zones, and no LLM can block this. It also writes an executive brief and gives the Strategist one instruction. |
| Commuters (500) | fixed rules in Mesa | ride, complain, switch, drop out and come back |

A round goes like this. The Strategist plans, the protection rule checks the plan and corrects it if needed, the market clears, and the commuters react. Then the Regulator audits the round and replays it with the profit rule, and finally the Strategist reflects on the result, answers the Regulator and updates its memory.

Every LLM answer has to match a Pydantic schema (`FleetDecision`, `Reflection`, `RegulatorReview`, `ExecutiveBrief`). If an answer is invalid, the agent is asked again with a note explaining what was wrong. If it keeps failing, VeloGrid falls back to the profit rule, so a simulation never crashes because of the LLM.

### SDGs and the PAER indicator

We chose SDG 10 (reduced inequalities) and SDG 11.2 (accessible transport for all). To measure them we defined PAER, the Peripheral Access Equity Ratio: scooters per resident in the priority zones divided by scooters per resident in the central zones. A value of 1 means equal access.

We divide by residents rather than by active riders on purpose. Otherwise the indicator could look better simply because people in poorer zones gave up on scooters. We tested thresholds of 0.80, 0.85, 0.90, 0.95 and 1.00, and kept 0.90 as the default.

## 4. Reproducing the results

All commands are run from the root of the repository. Simulations without an LLM take a few seconds. A 10-round run of the full system on Groq takes 10 to 12 minutes, because the rate limiter keeps us within the free tier (roughly 1,000 output tokens per minute and 200,000 tokens per day).

| Step | Command | Output |
|---|---|---|
| Class baseline | `cd "4 LLM Pipeline"` and then `uv run python crew_pipeline.py` (optionally `--hierarchical` or `--shock`) | `4 LLM Pipeline/outputs/` |
| Networks | `uv run python -m velogrid.network`, then `uv run python -m velogrid.plot_network` | metrics and network figures |
| Market and rules | `uv run python -m velogrid.market`, `velogrid.rules`, `velogrid.regulator`, `velogrid.plot_market` | tables and market figures |
| Simulation | `uv run python -m velogrid.run --cut 0.5` (other options: `--network radial`, `--velogrid static`, `--guardrail 0.9`, `--shock-round 6`), then `uv run python -m velogrid.plot_simulation` | run folder and figures |
| LLM Strategist | `uv run python -m velogrid.run --velogrid agentic --cut 0.5 --rounds 5` (`--llm mock` to run offline, `--backend direct` to skip CrewAI, `--agent-info v1` for the first prompt) | run folder with memory and LLM log |
| Governance | add `--regulator --partner`, then `uv run python -m velogrid.plot_regulator --run <name>` and `uv run python -m velogrid.plot_partner --run <name>` | audits, corrections and figures |
| Topology experiment | `uv run python -m velogrid.exp_topology` | `outputs/experiments/topology_*` |
| Consistency experiment | `uv run python -m velogrid.exp_consistency run`, then `... analyse` | `consistency_*` tables and figures |
| Shock experiment | `uv run python -m velogrid.exp_shock` | `shock_*` tables and figures |
| Final figures | `uv run python -m velogrid.make_figures` | `outputs/figures/final/` |
| Tests | `uv run pytest` | 49 passed |

Everything random uses a seed (42 by default, and 42 to 71 in the experiments). Once the decisions are fixed, the simulation is fully deterministic, so any Groq run can be replayed exactly from its logged decisions. We relied on this a lot to check the LLM results and to find out why things went wrong. The LLM answers themselves are not deterministic, which is what the consistency experiment measures.

## 5. Main results

![Overview of the main results](outputs/figures/final/fig21_results_overview.png)

### The network shape affects service, not prices

We compared the two networks in 5 scenarios, with 30 paired seeds each. In normal operation the small-world network had about half the bad rides of the radial one (42 against 81 per season), and profits were the same. After a 50% cut in VeloGrid's peripheral fleet, all priority residents were riding again by round 2.7 on the small-world network and by round 4.4 on the radial one, with less than half the operator switches. Once the protection rule was switched on, the difference between networks in profit, PAER and ridership disappeared. In other words, good governance can make up for a less connected network.

### On its own, the LLM Strategist rationalises its choices

The Strategist always quoted the tool numbers correctly, so we saw no arithmetic mistakes. Its reflections were a different story. It credited its own actions for outcomes that were really caused by the commuter network (confirmation bias, F16), and when information was missing it made up a cause that was the opposite of the real one (F18). Four runs of the same scenario chose four different strategies in round 2, from −30% to +40%, and none of them did better than the profit rule (they were 0.1% to 0.9% worse).

### A critic with a counterfactual fixes the learning

Because the Regulator replays every round with the profit rule, it can actually test what the Strategist claims. After being challenged, the Strategist changed its strategy based on outside evidence, and its lessons became correct. The failures that remained (F20 to F24) all went away once Python gave the LLMs the missing fact, whether that was which option was better, how a profit gap breaks down, or a benchmark PAER. Our takeaway is that the LLMs judge well when the facts are spelled out for them, and invent explanations when they are not.

### The protection rule guarantees the outcome, and here it even pays

After the cut, the rule moved 89 scooters to the periphery in round 1. The lowest share of priority residents still riding went from 67.6% to 99.9%, and VeloGrid's profit went up by 2 to 4%, because the allocation after the cut was simply inefficient. Without a disruption the rule does have a cost, but a small one: 386 € over 10 rounds (about 0.1% of profit) at a threshold of 0.90, and 1,835 € at 1.00, where it fires almost every round. That is why we kept 0.90.

### The governed pipeline is consistent

We ran the full system three times with exactly the same inputs, for 10 rounds each. The runs agreed with the most common decision 92.6% of the time, and all three agreed in 7 of the 9 rounds. All 94 agent steps produced valid JSON at the first attempt, with no fallbacks and no wrong numbers, and the profit varied by only 0.4% (coefficient of variation). The runs only split near the PAER threshold after the shock, where some chose to comply on their own and others let the protection rule correct them.

We also noticed something we had not designed for (observation O1). With the tighter cap after the shock, which is shared out in proportion to what each firm asks for, all three runs asked for 800 scooters. Asking for more got VeloGrid a bigger share of the cap: it ended up with 604 scooters on the street, below the discount threshold, and earned 231 € more. The Regulator did not notice, because none of its tools measures this kind of behaviour.

### A subsidy for the rival

With 30 seeds, the subsidy on its own helps consumers (consumer surplus up 11%) and costs VeloGrid 17.5% of its profit. The tighter cap on its own hurts consumers (down 24%) and raises both firms' profits, and when the two come together, the cap cancels out the gain for consumers. A subsidy of about 12 € per scooter is enough to make MetroMove the more profitable firm, and above roughly 15 € most of the extra subsidy just becomes MetroMove's profit. With the class rule that cuts only the entrant, VeloGrid would lose another 25% of profit. None of the scenarios produced dominance (HHI above 6,250) or predatory pricing.

The full list of figures, in the same order as in the report, is in [`outputs/figures/final/INDEX.md`](outputs/figures/final/INDEX.md).

## 6. Project requirements

| Requirement | Where it is |
|---|---|
| Mesa and NetworkX city with at least 8 different hubs | 10 zones of 3 types: `config.py`, `network.py`, `model.py` |
| A second network layer | commuter social contagion: `commuters.py` |
| At least 10 rounds | 10-round runs in the simulation and experiments: `model.py`, `exp_*.py` |
| Regulator checking HHI, predatory pricing and coverage | `regulator.py` (tools) and `regulator_agent.py` (agent) |
| Radial vs small-world comparison | `exp_topology.py` |
| At least 3 runs to test consistency | `exp_consistency.py` |
| SDG audit with 2 SDGs, 1 metric in Python and a guardrail through the Managing Partner | SDG 10 and SDG 11.2, PAER in `regulator.paer`, protection rule in `partner.py` |
| Observe, Recall, Plan, Act, Reflect, Update loop | `agentic.py` and `memory.py` |
| CrewAI with Pydantic schemas | `crew.py` (`output_pydantic`) |
| External shock (subsidy for MetroMove) | `model.py` (`--shock-round`) and `exp_shock.py` |
| pytest tests and README | `tests/` (49 tests) and this file |
| AI Usage and Reflection notebook | `AI_Usage_Reflection.ipynb` |

## 7. Tests

```powershell
uv run pytest
```

There are 49 tests spread over 6 files. They run completely offline, using the MockLLM and a few small fake LLMs, with the rate limiter turned off.

They check that the network has 10 connected hubs of 3 types and that the two topologies have the expected properties. On the market side, they check the Cournot best response, the class totals, that the discount only applies above 750 (not at exactly 750), both cap rules and the value of the best split (30,597.05 €). For the Regulator tools they test the HHI formula, that PAER equals 1 when access is equal, and that the protection rule reaches the threshold without changing the total fleet. They also cover the LLM safety net (reading JSON even when it comes wrapped in `<think>` tags or code fences, Pydantic limits, retries) and the agents themselves: for example, that the Regulator labels better and worse correctly in the case the LLM had read backwards, and that a bad CrewAI answer costs one call instead of four (F17). Finally, at the simulation level they check that the same seed gives the same result, that MetroMove converges to 575, that the guardrail keeps PAER at or above 0.90, that the counterfactual does not change the real round, that the full offline pipeline gives 152,021.50 €, and that the Partner replaces wrong numbers written by the LLM.

To make sure the tests really catch mistakes, we broke the code on purpose. Changing the discount to "750 or more" makes 5 tests fail, and removing the state restore after the counterfactual makes 2 tests fail.

## 8. Use of AI

We used an AI assistant (Claude) while developing the project, for code, explanations and drafting text. Separately, the system itself uses an LLM (`qwen/qwen3.8-27b` on Groq) as part of the model. Both are documented in [`AI_Usage_Reflection.ipynb`](AI_Usage_Reflection.ipynb), which lists the main prompts, every failure or hallucination we found (F1 to F24) with what we did about it, and the strategic behaviour from the consistency experiment (O1).

Some examples from the log: a tool name the LLM made up (F2), wrong arithmetic in the class baseline (F7), a bug in our own risk tool that the LLM trusted without question (F14), confirmation bias (F16), hidden repair calls made by CrewAI (F17), and a comparison read the wrong way round (F22).

As a team we agreed that everyone should understand every line of the code, that "the AI wrote it" is never an explanation, and that every result produced with AI had to be checked against the deterministic tools or by replaying the runs.

## 9. Limitations

The parameters (demand levels, costs, behaviour of the commuters) are illustrative and were not estimated from real Porto data, so the results say something about mechanisms, not about what would actually happen in the city.

The LLM results come from one open model and three runs on one network. That is what fit in the Groq free tier, which allows about 200,000 tokens per day. For the topology, shock and threshold experiments we used deterministic firms and 30 seeds instead.

MetroMove and the commuters follow fixed rules, and VeloGrid only controls the size and distribution of its fleet, not its prices.

Our consumer surplus formula counts scooters on the street without looking at where they are, so it can go up even when the periphery is badly served. For equity, PAER, ridership and waiting times are the better measures.

Finally, the Regulator only sees what its tools measure. It missed the inflated cap requests (O1). One way to fix this would be to share the cap according to each firm's past fleet rather than what it asks for.
