"""
Phase 7.4 - Result visualisations.

1. Two new figures
   * equity_frontier.png   - the SDG protection rule at different PAER thresholds
                              (none, 0.80, 0.85, 0.90, 0.95, 1.00): what it costs VeloGrid,
                              what it buys for the periphery, how often it fires.
                              Deterministic sweep, 30 seeds, two scenarios (shock only;
                              50% cut + shock). Saved in outputs/experiments/threshold_*.csv
   * results_overview.png  - the four headline results on one page (for the presentation)
2. The FINAL FIGURE PACK: the figures used in the report and the slides, copied into
   outputs/figures/final/ with numbers (fig01_..., fig02_...) and an INDEX.md that says what
   each figure shows and which report section / slide uses it.

  uv run python -m velogrid.make_figures              (about 1 minute the first time)
  uv run python -m velogrid.make_figures --rerun      (recompute the threshold sweep)

Needs the outputs of Phases 2-7 (exp_topology, exp_consistency analyse, exp_shock).
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from velogrid.config import SEED
from velogrid.firms import VeloGridRules
from velogrid.run import run_simulation

EXP, FIG = Path("outputs/experiments"), Path("outputs/figures")
FINAL = FIG / "final"
TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#ececec"
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00a888", "#9a9a9a"
THRESHOLDS = [None, 0.80, 0.85, 0.90, 0.95, 1.00]
SCENARIOS = {"Shock only (subsidy + cap from round 6)": dict(shock_round=6),
             "50% cut in round 1 + shock": dict(cut_fraction=0.5, shock_round=6)}

PACK = [  # (file in outputs/figures, final name, what it shows, where it is used)
    ("network_comparison.png", "network_comparison", "Radial vs small-world transit network of the 10 Porto zones", "Report 2 (city network) - Slide: the city"),
    ("market_equilibrium.png", "market_equilibrium", "Cournot equilibrium per zone: fleets, prices, margins", "Report 3 (market)"),
    ("cap_rules_shock.png", "cap_rules_shock", "Fleet-cap rules under the shock: proportional vs entrant-only", "Report 3 (city rules)"),
    ("sim_periphery_cut.png", "sim_periphery_cut", "50% periphery cut: contagion, recovery and the guardrail (Mesa)", "Report 4 (simulation)"),
    ("sim_shock.png", "sim_shock", "MetroMove shock in the Mesa simulation: fleets, profits, PAER", "Report 4 (simulation)"),
    ("phase5_agentic_loop.png", "agentic_loop", "Observe-Recall-Plan-Act-Reflect-Update loop of the LLM Strategist", "Report 5 (agentic design) - Slide: the agent"),
    ("phase5_decisions.png", "phase5_decisions", "Priority shift chosen by four single-agent Groq runs (Phase 5)", "Report 5 (results)"),
    ("phase5_outcomes.png", "phase5_outcomes", "PAER, profit and bad rides of the single-agent runs vs the profit rule", "Report 5 (results)"),
    ("phase6_governance.png", "governance_architecture", "Strategist, protection rule, Managing Partner, audit/counterfactual, Regulator", "Report 6 (governance) - Slide: architecture"),
    ("regulator_groq_regulator.png", "regulator_counterfactual", "Regulator audit: VeloGrid's decision vs the profit-rule counterfactual", "Report 6.1 (Regulator)"),
    ("partner_groq_partner.png", "partner_protection_rule", "Managing Partner: PAER of the plan vs on the street, cost of equity", "Report 6.2 (protection rule)"),
    ("phase6_configurations.png", "governance_layers", "What each governance layer adds (same scenario, six configurations)", "Report 6 (results) - Slide: governance"),
    ("topology_metrics.png", "topology_metrics", "Radial vs small-world: 5 scenarios x 30 seeds, 95% CI", "Report 7.1 - Slide: topology"),
    ("topology_contagion.png", "topology_contagion", "How the loss of riders spreads after the cut, by topology", "Report 7.1"),
    ("consistency_decisions.png", "consistency_decisions", "Decisions of three identical LLM pipeline runs (10 rounds)", "Report 7.2 - Slide: consistency"),
    ("consistency_outcomes.png", "consistency_outcomes", "PAER, profit and bad rides of the three identical runs", "Report 7.2"),
    ("shock_decomposition.png", "shock_decomposition", "Which part of the shock does what: subsidy vs tighter cap", "Report 7.3 - Slide: shock"),
    ("shock_subsidy_sweep.png", "shock_subsidy_sweep", "Effect of the size of the subsidy to MetroMove", "Report 7.3"),
    ("shock_responses.png", "shock_responses", "VeloGrid's strategies and city rules under the full shock", "Report 7.3"),
    ("equity_frontier.png", "equity_frontier", "Protection rule at PAER thresholds 0.80-1.00: cost vs benefit", "Report 6.2 / 7.4 (SDG audit) - Slide: SDGs"),
    ("results_overview.png", "results_overview", "The four headline results on one page", "Slide: key results; Report conclusions"),
]


# ---------------------------------------------------------------------------------
# threshold sweep
# ---------------------------------------------------------------------------------
def threshold_sweep(seeds: list[int], rerun: bool) -> pd.DataFrame:
    f = EXP / "threshold_runs.csv"
    if f.exists() and not rerun:
        return pd.read_csv(f)
    rows = []
    for sc, kw in SCENARIOS.items():
        for th in THRESHOLDS:
            for s in seeds:
                city, _ = run_simulation(rounds=10, seed=s, save=False, velogrid_cls=VeloGridRules,
                                         paer_threshold=th, **kw)
                rows.append({"scenario": sc, "threshold": th if th is not None else 0.0, "seed": s,
                             "profit_velogrid": city["profit_velogrid"].sum(),
                             "consumer_surplus": city["consumer_surplus"].sum(),
                             "equity_cost": city["equity_cost_eur"].sum(),
                             "rule_rounds": int(city["guardrail_triggered"].sum()),
                             "paer_min": city["paer_velogrid"].min(),
                             "paer_market_min": city["paer_market"].min(),
                             "riding_priority_min": city["riding_priority_%"].min(),
                             "bad_rides": city["bad_rides"].sum()})
            print(f"  threshold {th}: done ({sc})", flush=True)
    df = pd.DataFrame(rows)
    EXP.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    return df


def plot_frontier(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    g = df.groupby(["scenario", "threshold"]).mean(numeric_only=True).reset_index()
    base = g[g["threshold"] == 0].set_index("scenario")["profit_velogrid"]
    g["profit_change"] = g.apply(lambda r: r["profit_velogrid"] - base[r["scenario"]], axis=1)
    labels = ["none", "0.80", "0.85", "0.90", "0.95", "1.00"]
    x = np.arange(len(THRESHOLDS))
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.4))
    panels = [("profit_change", "VeloGrid profit vs no rule (EUR, 10 rounds)"),
              ("riding_priority_min", "Lowest % of priority residents riding"),
              ("rule_rounds", "Rounds in which the rule fired (of 10)")]
    for ax, (col, title) in zip(axs, panels):
        for (sc, color, mk) in [(list(SCENARIOS)[0], BLUE, "o"), (list(SCENARIOS)[1], ORANGE, "s")]:
            d = g[g["scenario"] == sc].sort_values("threshold")
            ax.plot(x, d[col], color=color, lw=2, marker=mk, ms=7, mec="white", mew=1.5, label=sc)
            if col == "profit_change":
                last = d[col].iloc[-1]
                ax.annotate(f"{last:+,.0f}", (x[-1], last), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8.5, color=TXT)
        if col == "profit_change":
            ax.axhline(0, color=GREY, lw=1)
        ax.axvspan(2.6, 3.4, color="#f4f4f4", zorder=0)
        ax.set_xticks(x, labels)
        ax.set_xlabel("PAER threshold of the protection rule", fontsize=9)
        ax.set_xlim(-0.3, len(x) - 0.4)
        ax.set_title(title, loc="left", fontsize=10, color=TXT)
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].text(3, axs[0].get_ylim()[1], "our default", ha="center", va="top", fontsize=8, color=TXT2)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("SDG protection rule: what each PAER threshold costs and buys (profit rule, mean of 30 seeds)",
                 x=0.01, ha="left", fontsize=12, weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    return g


# ---------------------------------------------------------------------------------
# one-page overview
# ---------------------------------------------------------------------------------
def plot_overview(out: Path) -> None:
    topo = pd.read_csv(EXP / "topology_runs.csv")
    shock = pd.read_csv(EXP / "shock_runs.csv")
    cons_f = EXP / "consistency_decisions.csv"
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.6))

    # (a) topology: recovery after the cut
    ax = axs[0, 0]
    d = topo[topo["scenario"] == "cut_profit_rule"]
    vals = [d[d["network"] == n]["recovery_round"].mean() for n in ("radial", "small_world")]
    bad = [d[d["network"] == n]["bad_rides_total"].mean() for n in ("radial", "small_world")]
    bars = ax.bar([0, 1], vals, color=[ORANGE, BLUE], width=0.55)
    for b, v, br in zip(bars, vals, bad):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"round {v:.1f}\n{br:.0f} bad rides",
                ha="center", va="bottom", fontsize=9, color=TXT)
    ax.set_xticks([0, 1], ["Radial (star)", "Small-world (mesh)"])
    ax.set_ylim(0, max(vals) * 1.45)
    ax.set_title("1. A meshed network recovers faster from a disruption\n"
                 "round in which all priority residents ride again (cut in round 1, 30 seeds)",
                 loc="left", fontsize=10, color=TXT)

    # (b) protection rule
    ax = axs[0, 1]
    sw = topo[topo["network"] == "small_world"]
    no, yes = sw[sw["scenario"] == "cut_profit_rule"], sw[sw["scenario"] == "cut_guardrail"]
    vals = [no["riding_priority_min"].mean(), yes["riding_priority_min"].mean()]
    dp = 100 * (yes["profit_velogrid"].mean() / no["profit_velogrid"].mean() - 1)
    bars = ax.bar([0, 1], vals, color=[GREY, GREEN], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color=TXT)
    ax.text(1, vals[1] / 2, f"VeloGrid profit\n{dp:+.1f}%", ha="center", va="center", fontsize=9, color="white", weight="bold")
    ax.set_xticks([0, 1], ["Profit rule only", "With protection rule\n(PAER >= 0.90)"])
    ax.set_ylim(0, 115)
    ax.set_title("2. The SDG protection rule keeps the periphery riding - and pays\n"
                 "lowest % of priority residents riding (50% cut, small-world, 30 seeds)",
                 loc="left", fontsize=10, color=TXT)

    # (c) LLM consistency
    ax = axs[1, 0]
    if cons_f.exists():
        c = pd.read_csv(cons_f)
        c = c[c["decision"] != "initial"]
        agree = c.groupby("round")["decision"].agg(lambda s: 100 * s.value_counts().iloc[0] / len(s))
        n_runs = c["run"].nunique()
        ax.bar(agree.index, agree.values, color=[BLUE if v == 100 else ORANGE for v in agree.values], width=0.65)
        for r, v in agree.items():
            ax.text(r, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.5, color=TXT)
        ax.axvline(5.5, color=GREY, lw=1, ls=":")
        ax.text(5.6, 108, "shock", fontsize=8, color=TXT2)
        ax.set_xticks(agree.index, [f"R{r}" for r in agree.index])
        ax.set_ylim(0, 118)
        ax.set_title(f"3. The governed LLM pipeline is consistent\n"
                     f"% of {n_runs} identical runs taking the same decision, per round "
                     f"(overall {agree.mean():.0f}%)", loc="left", fontsize=10, color=TXT)
    else:
        ax.text(0.5, 0.5, "run exp_consistency analyse first", ha="center", transform=ax.transAxes)

    # (d) subsidy
    ax = axs[1, 1]
    b = shock[shock["part"] == "B"].groupby("subsidy_eur").mean(numeric_only=True).sort_index()
    ax.plot(b.index, b["vg_profit_after"] / 1000, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5)
    ax.plot(b.index, b["mm_profit_after"] / 1000, color=ORANGE, lw=2, marker="s", ms=7, mec="white", mew=1.5)
    ax.annotate("VeloGrid", (b.index[-1], b["vg_profit_after"].iloc[-1] / 1000), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=TXT)
    ax.annotate("MetroMove", (b.index[-1], b["mm_profit_after"].iloc[-1] / 1000), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=TXT)
    ax.set_xlim(b.index.min() - 1, b.index.max() + 6)
    ax.set_xlabel("Subsidy to MetroMove (EUR per scooter)", fontsize=9)
    ax.set_ylabel("profit per round (thousand EUR)", fontsize=9)
    ax.set_title("4. A subsidy of ~12 EUR/scooter makes the rival the market leader\n"
                 "profit per round after the subsidy (cap unchanged, 30 seeds)",
                 loc="left", fontsize=10, color=TXT)

    for ax in axs.flat:
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("VeloGrid in Porto: key results", x=0.01, ha="left", fontsize=14, weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------------------------
def build_pack() -> None:
    FINAL.mkdir(parents=True, exist_ok=True)
    lines = ["# Final figure pack", "",
             "Generated by `uv run python -m velogrid.make_figures`. Numbers follow the order of the report.", "",
             "| # | File | What it shows | Used in |", "|---|---|---|---|"]
    missing = []
    for i, (src, name, what, where) in enumerate(PACK, 1):
        dst = f"fig{i:02d}_{name}.png"
        if (FIG / src).exists():
            shutil.copy2(FIG / src, FINAL / dst)
            lines.append(f"| {i} | `{dst}` | {what} | {where} |")
        else:
            missing.append(src)
            lines.append(f"| {i} | *missing: `{src}`* | {what} | {where} |")
    (FINAL / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nFinal pack: {len(PACK) - len(missing)} of {len(PACK)} figures copied to {FINAL}/ (see INDEX.md)")
    if missing:
        print("Missing (save them in outputs/figures/ and run again):")
        for m in missing:
            print(f"  - {m}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--rerun", action="store_true", help="recompute the threshold sweep")
    a = p.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    df = threshold_sweep(list(range(SEED, SEED + a.seeds)), a.rerun)
    g = plot_frontier(df, FIG / "equity_frontier.png")
    g.to_csv(EXP / "threshold_summary.csv", index=False)
    plot_overview(FIG / "results_overview.png")
    pd.set_option("display.width", 200)
    show = g[["scenario", "threshold", "profit_change", "equity_cost", "rule_rounds", "paer_min",
              "riding_priority_min", "bad_rides", "consumer_surplus"]].copy()
    show["threshold"] = show["threshold"].replace(0.0, "none")
    print("\nPROTECTION RULE AT DIFFERENT PAER THRESHOLDS (10 rounds, mean of all seeds):")
    print(show.round(2).to_string(index=False))
    build_pack()


if __name__ == "__main__":
    main()