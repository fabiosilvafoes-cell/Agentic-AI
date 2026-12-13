# VeloGrid vs MetroMove — Agentic AI with ABM, LLMs and Social Networks

**Course:** Agentic AI — Project 2 (FEP, University of Porto)
**Deliverables:** code repository (this README + pytest suite), written report (6–12 pages), presentation (18 Dec 2026) and the notebook `AI_Usage_Reflection.ipynb`.

This repository extends the class baseline *Project Aura* (a Cournot duopoly between the e-scooter operators **VeloGrid** and **MetroMove**, solved by a crew of 4 CrewAI agents) into a **city-scale agent-based model of Porto**. In this model:

- the market is solved **zone by zone** over a transit network of 10 heterogeneous hubs (NetworkX);
- **500 commuters** ride, switch operator or stop riding, influenced by their friends (Mesa + a Watts–Strogatz social network);
- VeloGrid's fleet strategy is decided by an **LLM agent** with memory and an Observe → Recall → Plan → Act → Reflect → Update loop (CrewAI + Pydantic, Groq);
- a **governance layer** audits and corrects that agent: an independent **Regulator** (HHI, predatory pricing, coverage, counterfactual) and a **Managing Partner** who enforces an **SDG protection rule** (SDG 10 and SDG 11.2, measured by our indicator **PAER**).

> **The golden rule of the design:** *the LLMs decide, the tools compute.* Every number (prices, profits, PAER, HHI, counterfactuals) comes from deterministic Python tools. The LLMs only choose strategy parameters, write rationales and judge evidence. Where an LLM contradicts a tool, the tool wins and the override is logged.

---

## Contents

1. [Quick start](#1-quick-start)
2. [Repository structure](#2-repository-structure)
3. [The model in one page](#3-the-model-in-one-page)
4. [How to reproduce everything](#4-how-to-reproduce-everything-phase-by-phase)
5. [Key results](#5-key-results)
6. [Requirements checklist](#6-requirements-checklist-project-brief)
7. [Tests](#7-tests)
8. [Use of AI and reflection](#8-use-of-ai-and-reflection)
9. [Limitations](#9-limitations)

---

## 1. Quick start

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/), and a free [Groq](https://console.groq.com) API key. The key is only needed for the LLM runs; everything else runs offline.

```powershell
# 1. Install uv (Windows PowerShell; on Mac/Linux: curl -LsSf https://astral.sh/uv/install.sh | sh)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Clone and install the dependencies (CrewAI, Mesa, NetworkX, pandas, matplotlib, pytest)
git clone https://github.com/fabiosilvafoes-cell/Agentic-AI.git
cd Agentic-AI
uv sync

# 3. Configure the LLM: copy .env.example to .env and paste your Groq key into LLM_API_KEY
copy .env.example .env

# 4. Check the connection (one short call) and run the test suite (offline, ~20 s)
uv run python check_groq.py
uv run pytest
```

`.env` contains:

```
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=<your key>
LLM_MODEL=qwen/qwen3.8-27b
```

- The `.env` file is in `.gitignore` and must **never** be committed. Each team member uses their own key.
- If CrewAI asks *"Share this execution trace with CrewAI?"*, answer **N**. Our code also disables tracing.
- **No key?** Every LLM command accepts `--llm mock`. This is a deterministic offline LLM used for testing; it shows how the pipeline works but not how a real model behaves.

---

## 2. Repository structure

```
Agentic-AI/
├── README.md                     this file
├── AI_Usage_Reflection.ipynb     AI usage log: prompts, failures F1–F24, observation O1, corrective actions
├── check_groq.py                 one-call test of the LLM connection in .env
├── .env.example                  template for .env (Groq endpoint, key, model)
├── pyproject.toml / uv.lock      dependencies (uv)
├── pytest.ini                    test configuration
│
├── 4 LLM Pipeline/               PHASE 0 - the class baseline "Project Aura", reproduced on Groq
│   ├── crew_pipeline.py          4-agent CrewAI crew (sequential / --hierarchical / --shock)
│   ├── llm_config.py, schemas.py, tools.py
│   └── outputs/                  board memos and run statistics of the 3 baseline runs
│
├── velogrid/                     OUR MODEL (one module per phase)
│   ├── config.py                 every parameter in one place (zones, costs, rules, thresholds, seeds)
│   ├── network.py                Phase 2  - radial and small-world transit networks + SNA metrics
│   ├── market.py                 Phase 3  - Cournot equilibrium zone by zone
│   ├── rules.py                  Phase 3  - city rules: fleet cap, 15% discount, best split of 750 scooters
│   ├── regulator.py              Phase 3  - Regulator tools: HHI, predatory pricing, PAER, equity rebalance
│   ├── commuters.py              Phase 4  - Commuter agents (Mesa) + Watts-Strogatz social network
│   ├── firms.py                  Phase 4  - firm agents: MetroMove (best response), VeloGrid rule-based variants
│   ├── model.py                  Phase 4  - CityModel: the round loop, shock, guardrail, counterfactual, logging
│   ├── run.py                    Phase 4+ - command-line entry point for one simulation
│   ├── memory.py                 Phase 5.1 - the agent's memory (plan, expected vs realised, lessons)
│   ├── llm.py                    Phase 5.2 - Groq connection, rate limiter, JSON extraction, retries, MockLLM
│   ├── agentic.py                Phase 5.2 - the LLM Strategist and its Observe-...-Update loop
│   ├── crew.py                   Phase 5.3 - CrewAI Agent/Task/Crew with Pydantic output (output_pydantic)
│   ├── regulator_agent.py        Phase 6.1 - the Regulator agent (audit + counterfactual + LLM critic)
│   ├── partner.py                Phase 6.2 - the Managing Partner and the SDG protection rule
│   ├── exp_topology.py           Phase 7.1 - radial vs small-world experiment (30 paired seeds)
│   ├── exp_consistency.py        Phase 7.2 - N = 3 identical LLM pipeline runs: decision stability
│   ├── exp_shock.py              Phase 7.3 - external shock: subsidy to MetroMove
│   ├── make_figures.py           Phase 7.4 - PAER threshold sweep, overview figure, final figure pack
│   └── plot_*.py                 figures of Phases 2-6
│
├── tests/                        PHASE 8 - 49 pytest tests (offline, no API calls)
│
└── outputs/
    ├── network_metrics.csv, zone_metrics_*.csv    Phase 2 metrics
    ├── runs/                     one folder per simulation (city.csv, zones.csv, memory, LLM logs ...)
    ├── experiments/              tables of the Phase 7 experiments (runs, summaries, 95% CIs)
    └── figures/
        └── final/                the 21 figures of the report, numbered, with INDEX.md
```

**What is inside a run folder** (`outputs/runs/<name>/`):

| File | Content |
|---|---|
| `city.csv` | one row per round: fleets, profits, consumer surplus, PAER, riders, bad rides, switches, guardrail, regulator verdict, counterfactual |
| `zones.csv` | one row per zone and round: scooters, prices, HHI, riders, waiting time |
| `memory.json` | the Strategist's memory: plan, expected vs realised profit, rationale, lesson |
| `llm_log.json`, `regulator_llm_log.json`, `partner_llm_log.json` | every LLM call: raw answer, validity, attempt, tokens, waiting time |
| `regulator.json`, `partner.json` | the Regulator's audits and reviews; the Managing Partner's corrections and executive briefs |
| `params.json` | the exact settings of the run |

**The LLM runs kept as evidence** (all on Groq `qwen/qwen3.8-27b`, small-world network, seed 42):

| Folder | Phase | What it shows |
|---|---|---|
| `groq_test` | 5.2 | first agentic run (no disruption): 5/5 valid decisions |
| `groq_cut` | 5.2 | Strategist v1 after a 50% periphery cut |
| `groq_cut_v2` | 5.2 | v2 with a faulty service-risk tool (AI log F14) |
| `groq_cut_v2b` | 5.2 | v2 with the tool fixed: confirmation bias in reflection (F16) |
| `groq_crewai` | 5.3 | the same loop through CrewAI + Pydantic: inverted cause in reflection (F18) |
| `groq_regulator` | 6.1 | first version of the Regulator (F20–F22) |
| `groq_regulator_v2` | 6.1 | Regulator with tool-judged differences: correct lessons |
| `groq_partner` | 6.2 | full system: Strategist + Regulator + Managing Partner |
| `consistency_small_world_run1-3` | 7.2 | three identical runs of the full system, 10 rounds |

---

## 3. The model in one page

### 3.1 City and market
- **10 zones of Porto**, each with a type (central, intermediate, peripheral), a demand intercept `a_v` and geographic coordinates: Trindade, Aliados, Boavista, Asprela, Campanha, Matosinhos, Bonfim, Maia, Aldoar, Rio Tinto.
- **Equity-priority zones:** Campanha, Aldoar and Rio Tinto. **Central reference zones:** Trindade, Aliados and Boavista.
- **Two transit networks** (`network.py`):
  - **radial:** a star around the Trindade hub, 9 links;
  - **small-world:** a geographic mesh with rewiring, 22 links, clustering 0.37, average trip 23.4 min instead of 28.8 min.
- **Market:** zone-level Cournot competition, with price `P_v = a_v − 0.5·(q1 + q2)` and marginal costs of 35 € (VeloGrid) and 45 € (MetroMove). Summed over the zones, the equilibrium reproduces the class totals (766.67 / 566.67 scooters).
- **City rules** (`rules.py`):
  - a fleet cap of 1,400 scooters, cut **proportionally** when exceeded;
  - a 15% price discount for any operator with **more than 750** scooters on the street.

  VeloGrid's best response under these rules is the profit-maximising split of **750** scooters (Lagrange allocation).

### 3.2 Commuters and the second layer (social contagion)
- **500 commuters** (Mesa agents) live in the zones in proportion to demand. Every round each one rides with an operator, may have a **bad ride** (waiting more than 10 minutes, or a price above their limit), and then:
  - **switches** operator if enough of their friends complain;
  - **stops riding** if both operators fail them;
  - **rejoins** if happy friends ride again.
- **Friendships:** a Watts–Strogatz network (k = 6, p = 0.1) over a geographic ring of zones; each commuter has an individual tolerance between 20% and 50%.
- **Feedback into the market:** zone demand falls with the share of residents who stopped riding. Scooters in neighbouring zones count partly as reachable (10% spill-over, weighted by travel time), which is how the **transit topology** affects service.

### 3.3 The agents

| Agent | Type | Role |
|---|---|---|
| **Strategist** (VeloGrid) | LLM — CrewAI Agent | Each round it chooses `total_fleet` (0–800) and `priority_shift_pct` (−50% to +50%) from a menu of options whose profit, PAER, discount and expected bad rides are computed by tools; it then reflects on the outcome and writes a lesson |
| **MetroMove** | rule-based | moves halfway towards its best response to VeloGrid's last fleet |
| **Regulator** | tools + LLM critic | audits HHI (dominance above 6,250), below-cost pricing in hub zones and PAER. It **replays the same round with the profit rule** (counterfactual), tests the Strategist's stated reason, challenges it and escalates to the Partner |
| **Managing Partner** | tools + LLM | **protection rule:** if the plan's PAER is below the threshold (default 0.90), scooters are moved from central to priority zones (no LLM can veto this). Writes an `ExecutiveBrief` (SDGs, cost of equity) and gives one instruction to the Strategist |
| **Commuters** (500) | rule-based (Mesa) | ride, complain, switch, drop out, rejoin |

Each round runs in this order:
1. the Strategist plans (Observe → Recall → Plan → Act);
2. the protection rule checks and corrects the plan;
3. the market clears;
4. the commuters react;
5. the Regulator audits the round and replays it with the profit rule;
6. the Strategist reflects, answering the Regulator, and updates its memory.

All LLM outputs are **Pydantic contracts** (`FleetDecision`, `Reflection`, `RegulatorReview`, `ExecutiveBrief`). An invalid answer is retried with a correction message; after the retries VeloGrid falls back to the profit rule, so a simulation never stops.

### 3.4 SDGs and the indicator
- **SDG 10** (reduced inequalities) and **SDG 11.2** (accessible transport for all).
- **PAER (Peripheral Access Equity Ratio)** = scooters per resident in the priority zones ÷ scooters per resident in the central zones. A value of 1 means equal access.
- PAER is divided by **residents**, not by active riders, so that the indicator cannot "improve" because people in poor zones give up.
- Thresholds tested: 0.80, 0.85, **0.90 (default)**, 0.95 and 1.00.

---

## 4. How to reproduce everything (phase by phase)

All commands run from the repository root. Runs without an LLM take seconds; each 10-round Groq run of the full system takes about 10–12 minutes, because the rate limiter respects the free tier (about 1,000 output tokens per minute and about 200,000 tokens per day).

| Phase | Command | Output |
|---|---|---|
| 0 — class baseline | `cd "4 LLM Pipeline"` then `uv run python crew_pipeline.py` (add `--hierarchical` or `--shock`) | `4 LLM Pipeline/outputs/` |
| 2 — networks | `uv run python -m velogrid.network` then `uv run python -m velogrid.plot_network` | metrics CSVs, network figures |
| 3 — market & rules | `uv run python -m velogrid.market`, `velogrid.rules`, `velogrid.regulator`, `velogrid.plot_market` | printed tables, market figures |
| 4 — simulation | `uv run python -m velogrid.run --cut 0.5` (options: `--network radial`, `--velogrid static`, `--guardrail 0.9`, `--shock-round 6`) then `uv run python -m velogrid.plot_simulation` | `outputs/runs/`, simulation figures |
| 5 — LLM Strategist | `uv run python -m velogrid.run --velogrid agentic --cut 0.5 --rounds 5` (`--llm mock` offline; `--backend direct` skips CrewAI; `--agent-info v1` for the first prompt version) | run folder with `memory.json`, `llm_log.json` |
| 6 — governance | add `--regulator --partner`, then `uv run python -m velogrid.plot_regulator --run <name>` and `uv run python -m velogrid.plot_partner --run <name>` | `regulator.json`, `partner.json`, figures |
| 7.1 — topology | `uv run python -m velogrid.exp_topology` | `outputs/experiments/topology_*` |
| 7.2 — consistency | `uv run python -m velogrid.exp_consistency run` then `uv run python -m velogrid.exp_consistency analyse` | `consistency_*` tables and figures |
| 7.3 — shock | `uv run python -m velogrid.exp_shock` | `shock_*` tables and figures |
| 7.4 — figures | `uv run python -m velogrid.make_figures` | `threshold_*`, `outputs/figures/final/` |
| 8 — tests | `uv run pytest` | 49 passed |

**Reproducibility:**
- All stochastic parts use seeds (default seed 42; experiments use seeds 42–71).
- With fixed decisions the simulation is **deterministic**, so any Groq run can be replayed exactly from its logged decisions. We used this to verify every LLM result and to diagnose failures.
- LLM answers themselves are not deterministic; their variability is measured in Phase 7.2.

---

## 5. Key results

![Key results](outputs/figures/final/fig21_results_overview.png)

**1. The topology matters for service quality, not for prices** (Phase 7.1; 5 scenarios × 2 networks × 30 paired seeds, 95% CIs).
- In normal operation the small-world network has **half the bad rides** of the radial one (42 vs 81 per season), with identical profits.
- After a 50% cut of VeloGrid's peripheral fleet, priority residents are all riding again by **round 2.7 vs round 4.4**, with less than half the operator switches.
- With the protection rule active, the topology effect on profit, PAER and ridership **disappears**: governance substitutes for network redundancy.

**2. An LLM Strategist alone rationalises its own decisions** (Phase 5).
- It quoted tool numbers correctly, so there were no arithmetic errors.
- But its reflections attributed outcomes to its own actions when the commuter network explained them (confirmation bias, F16), and invented an inverted cause when information was missing (F18).
- Four runs of the same scenario chose four different round-2 strategies (−30% to +40%). None beat the profit rule (−0.1% to −0.9% profit).

**3. An independent critic with a counterfactual fixes the learning** (Phase 6.1).
- Replaying each round with the profit rule let the Regulator test the Strategist's claims. After the challenges the Strategist **changed its strategy because of external evidence**, and its lessons became factually correct.
- Every remaining failure (F20–F24) disappeared when Python supplied the missing fact: a judged difference, a decomposed profit gap, a benchmark PAER. *The LLMs judge well when the facts are explicit, and invent explanations when they are not.*

**4. The SDG protection rule guarantees the outcome, and here it pays** (Phases 6.2 and 7.4).
- After the cut, the rule moved 89 scooters to the periphery in round 1. The lowest share of priority residents riding went from **67.6% to 99.9%**, and VeloGrid's profit **rose** by 2–4% (the cut was an inefficient allocation).
- Without a disruption the rule has a real but small cost: **386 € over 10 rounds (≈ 0.1% of profit) at a threshold of 0.90**, and 1,835 € at 1.00, where it fires in almost every round. **0.90 is a good balance.**

**5. The governed LLM pipeline is consistent** (Phase 7.2; 3 identical 10-round runs).
- **92.6%** agreement with the modal decision; all 3 runs agree in 7 of 9 rounds.
- **100% valid JSON** at the first attempt (94 agent steps), 0 fallbacks, 0 number errors.
- Profit coefficient of variation: 0.4%.
- Runs only diverged near the PAER threshold after the shock: comply proactively, or let the protection rule correct?
- **Observation O1:** under the shock's tighter, proportionally rationed cap, all three runs **requested 800 scooters to obtain a larger share of the cap** (604 on the street, no discount, +231 €). This is strategic behaviour that the Regulator did not detect, because no tool measures it.

**6. A subsidy to the rival** (Phase 7.3; 30 seeds).
- The subsidy alone helps consumers (+11% consumer surplus) and costs VeloGrid 17.5% of its profit.
- The tighter cap alone **hurts consumers (−24%)** and raises both firms' profits.
- Combined, the cap cancels the consumer gain.
- About **12 € per scooter** of subsidy is enough to make MetroMove the more profitable firm. Beyond ~15 € the extra subsidy mostly becomes MetroMove profit.
- The class "entrant-only" cap rule would cut VeloGrid's profit by a further 25%.
- No scenario produced dominance (HHI > 6,250) or predatory pricing.

All figures, numbered in report order: [`outputs/figures/final/INDEX.md`](outputs/figures/final/INDEX.md).

---

## 6. Requirements checklist (project brief)

| Requirement | Where |
|---|---|
| Mesa + NetworkX city graph with ≥ 8 heterogeneous hubs | 10 zones, 3 types — `config.py`, `network.py`, `model.py` |
| A second network layer | commuter social contagion (Watts–Strogatz) — `commuters.py` |
| T ≥ 10 rounds | 10-round runs in Phases 4 and 7 — `model.py`, `exp_*.py` |
| Regulator with HHI, predatory-pricing and coverage checks | `regulator.py` (tools), `regulator_agent.py` (agent) |
| Topology sweep (radial vs small-world) | `exp_topology.py` (Phase 7.1) |
| N ≥ 3 runs for agentic consistency | `exp_consistency.py` (Phase 7.2) |
| SDG audit: 2 SDGs, 1 metric in Python, guardrail via the Managing Partner | SDG 10 + SDG 11.2, PAER (`regulator.paer`), protection rule (`partner.py`) |
| Agentic loop Observe → Recall → Plan → Act → Reflect → Update | `agentic.py` + `memory.py` |
| CrewAI with Pydantic schemas | `crew.py` (`output_pydantic`) |
| External shock (subsidy for MetroMove) | `model.py` (`--shock-round`), `exp_shock.py` |
| pytest suite and README | `tests/` (49 tests), this file |
| AI Usage & Reflection notebook | `AI_Usage_Reflection.ipynb` |

---

## 7. Tests

```powershell
uv run pytest
```

There are **49 tests** in 6 files. They run fully offline (MockLLM and small fake LLMs; the rate limiter is switched off) and cover:
- **network:** 10 connected hubs of 3 types; radial vs small-world properties; reproducibility;
- **market and rules:** the Cournot best response; the class totals; the discount applies strictly above 750; both cap rules; the best split (30,597.05 €);
- **Regulator tools:** the HHI formula; PAER = 1 for equal access; the protection rule reaches the threshold without changing the fleet;
- **memory and LLM safety net:** JSON extraction with `<think>` tags and code fences; Pydantic bounds; retry and give-up behaviour;
- **agents:** the shift keeps the total fleet; the Regulator labels "better/worse" correctly (the case the LLM read backwards); the expected-profit gap decomposition; CrewAI returns Pydantic objects and **a bad answer costs one call, not four** (F17);
- **simulation:** same seed gives the same result; MetroMove converges to 575; the guardrail keeps PAER ≥ 0.90; **the counterfactual does not change the real round**; the full offline pipeline reproduces 152,021.50 €; **the Partner replaces wrong numbers written by the LLM**.

We checked that the tests detect real errors. Changing the discount to "750 or more" makes 5 tests fail; removing the state restore after the counterfactual makes 2 tests fail.

---

## 8. Use of AI and reflection

This project was developed **with the help of an AI assistant (Claude)** for code, explanations and drafting, and uses an LLM (Groq `qwen/qwen3.8-27b`) **inside** the system. Both uses are documented in [`AI_Usage_Reflection.ipynb`](AI_Usage_Reflection.ipynb):
- the main prompts;
- every **failure or hallucination** we found (F1–F24) and its corrective action;
- the strategic behaviour observed in Phase 7.2 (O1).

A few examples:
- **F2:** a hallucinated tool name;
- **F7:** hallucinated arithmetic in the class baseline;
- **F14:** a bug in our own risk tool that the LLM trusted blindly;
- **F16:** confirmation bias;
- **F17:** hidden repair calls made by CrewAI;
- **F22:** a comparison read backwards.

Team rules:
- every member must understand every line;
- "the AI generated it" is not an explanation;
- all AI-generated results were verified against deterministic tools or by replaying runs.

---

## 9. Limitations

- **Calibration:** demand intercepts, costs and behavioural parameters are illustrative, not estimated from Porto data. The results are about mechanisms, not forecasts.
- **One model, few LLM runs:** the LLM results use one open model and N = 3 runs on one network, a sample sized to fit the Groq free tier (~200k tokens/day). Topology, shock and threshold effects were measured with deterministic firms over 30 seeds instead.
- **Rule-based rival:** MetroMove and the commuters follow fixed rules, and VeloGrid controls fleet size and distribution, not prices.
- **Consumer surplus:** our formula counts scooters on the street, not where they are. It can rise when the periphery is under-served, so PAER, ridership and waiting times are the right measures of equity.
- **What the Regulator cannot see:** the Regulator only sees what its tools measure. The cap-request inflation (O1) went undetected. A policy fix would allocate the cap by historical fleet instead of requests.
