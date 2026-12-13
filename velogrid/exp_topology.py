"""
Phase 7.1 - Topology experiment: radial vs small-world transit network.

Design
  * The SAME scenario is run on both networks with the SAME seeds (paired design):
    only the transit network differs. The seed changes the stochastic parts
    (commuters' tolerance and price limits, friendship network, wait noise).
  * 5 scenarios x 2 networks x N seeds (default 30), 10 rounds each, deterministic
    firms (no LLM), so differences come from the topology alone:
      baseline          profit rule, no disruption
      cut_profit_rule   50% of VeloGrid's priority-zone scooters cut in round 1, profit rule
      cut_static        same cut, VeloGrid never adapts (pure contagion test)
      cut_guardrail     same cut, profit rule + protection rule (PAER >= 0.90)
      shock_guardrail   MetroMove cost shock from round 6, profit rule + protection rule
  * For each metric: mean per network and the paired difference
    (small-world minus radial) with a 95% confidence interval.

  uv run python -m velogrid.exp_topology            (30 seeds, about 1 minute)
  uv run python -m velogrid.exp_topology --seeds 10 (faster)

Outputs (outputs/experiments/):
  topology_runs.csv      one row per run (scenario, network, seed, metrics)
  topology_summary.csv   mean per network + paired difference and 95% CI
  figures: outputs/figures/topology_metrics.png, topology_contagion.png
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from velogrid.config import SEED
from velogrid.firms import VeloGridRules, VeloGridStatic
from velogrid.run import run_simulation

NETWORKS = ["radial", "small_world"]
SCENARIOS = {
    "baseline":        dict(velogrid_cls=VeloGridRules),
    "cut_profit_rule": dict(velogrid_cls=VeloGridRules, cut_fraction=0.5),
    "cut_static":      dict(velogrid_cls=VeloGridStatic, cut_fraction=0.5),
    "cut_guardrail":   dict(velogrid_cls=VeloGridRules, cut_fraction=0.5, paer_threshold=0.90),
    "shock_guardrail": dict(velogrid_cls=VeloGridRules, shock_round=6, paer_threshold=0.90),
}
LABELS = {"baseline": "Baseline", "cut_profit_rule": "Cut +\nprofit rule",
          "cut_static": "Cut +\nno reaction", "cut_guardrail": "Cut +\nguardrail",
          "shock_guardrail": "Shock +\nguardrail"}
METRICS = {   # column: (label, higher_is_better)
    "profit_velogrid": ("VeloGrid profit, 10 rounds (EUR)", True),
    "profit_metromove": ("MetroMove profit, 10 rounds (EUR)", None),
    "consumer_surplus": ("Consumer surplus, 10 rounds (EUR)", True),
    "paer_velogrid_mean": ("Mean PAER VeloGrid", True),
    "paer_market_mean": ("Mean PAER market", True),
    "riding_priority_min": ("Lowest % of priority residents riding", True),
    "riding_final": ("% of all residents riding, round 10", True),
    "recovery_round": ("Round when priority riding is back to 100%", False),
    "bad_rides_total": ("Bad rides, 10 rounds", False),
    "switched_total": ("Operator switches, 10 rounds", False),
    "dropped_total": ("Drop-outs, 10 rounds", False),
    "wait_priority_mean": ("Mean wait in priority zones (min)", False),
    "wait_central_mean": ("Mean wait in central zones (min)", False),
    "equity_cost_total": ("Cost of equity, 10 rounds (EUR)", False),
    "guardrail_rounds": ("Rounds the guardrail fired", False),
}
SW, RAD, GRID, TXT = "#257de0", "#f47230", "#ececec", "#1f1f1f"


def run_metrics(city: pd.DataFrame, zones: pd.DataFrame) -> dict:
    after = city[city["round"] >= 2]
    full = after[after["riding_priority_%"] >= 100.0]
    prio, cent = zones[zones["priority"]], zones[~zones["priority"]]
    return {
        "profit_velogrid": city["profit_velogrid"].sum(),
        "profit_metromove": city["profit_metromove"].sum(),
        "consumer_surplus": city["consumer_surplus"].sum(),
        "paer_velogrid_mean": city["paer_velogrid"].mean(),
        "paer_market_mean": city["paer_market"].mean(),
        "riding_priority_min": city["riding_priority_%"].min(),
        "riding_final": city["riding_%"].iloc[-1],
        "recovery_round": full["round"].min() if len(full) else np.nan,
        "bad_rides_total": city["bad_rides"].sum(),
        "switched_total": city["switched"].sum(),
        "dropped_total": city["dropped"].sum(),
        "wait_priority_mean": prio["avg_wait_min"].mean(),
        "wait_central_mean": cent["avg_wait_min"].mean(),
        "equity_cost_total": city["equity_cost_eur"].sum(),
        "guardrail_rounds": int(city["guardrail_triggered"].sum()),
    }


def t_crit(n: int) -> float:
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, n - 1))
    except ImportError:            # normal approximation if scipy is not installed
        return 1.96


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sc in SCENARIOS:
        d = runs[runs["scenario"] == sc]
        wide = d.pivot(index="seed", columns="network")
        for col, (label, better) in METRICS.items():
            rad, sw = wide[(col, "radial")], wide[(col, "small_world")]
            diff = (sw - rad).dropna()
            n = len(diff)
            half = t_crit(n) * diff.std(ddof=1) / math.sqrt(n) if n > 1 else np.nan
            lo, hi = diff.mean() - half, diff.mean() + half
            signif = n > 1 and (lo > 0 or hi < 0)
            verdict = "no clear difference"
            if signif and better is not None:
                verdict = "small-world better" if (diff.mean() > 0) == better else "radial better"
            elif signif:
                verdict = "small-world higher" if diff.mean() > 0 else "radial higher"
            rows.append({"scenario": sc, "metric": col, "label": label,
                         "radial_mean": rad.mean(), "small_world_mean": sw.mean(),
                         "diff_sw_minus_radial": diff.mean(), "ci95_low": lo, "ci95_high": hi,
                         "n_pairs": n, "verdict": verdict})
    return pd.DataFrame(rows)


def plot_metrics(runs: pd.DataFrame, out: Path) -> None:
    panels = [("bad_rides_total", "Bad rides (10 rounds)"),
              ("riding_priority_min", "Lowest % of priority residents riding"),
              ("consumer_surplus", "Consumer surplus (thousand EUR, 10 rounds)"),
              ("profit_velogrid", "VeloGrid profit (thousand EUR, 10 rounds)")]
    scen = list(SCENARIOS)
    x = np.arange(len(scen))
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.2))
    for ax, (col, title) in zip(axs.flat, panels):
        scale = 1000 if "EUR" in title else 1
        for i, (net, color, lab) in enumerate([("radial", RAD, "Radial (star around Trindade)"),
                                               ("small_world", SW, "Small-world (mesh)")]):
            g = runs[runs["network"] == net].groupby("scenario")[col]
            mean = g.mean().reindex(scen) / scale
            n = g.count().reindex(scen)
            ci = t_crit(int(n.iloc[0])) * g.std(ddof=1).reindex(scen) / np.sqrt(n) / scale
            ax.bar(x + (i - 0.5) * 0.38, mean, width=0.36, color=color, label=lab,
                   yerr=ci, error_kw=dict(ecolor="#4a4a4a", lw=1, capsize=3))
        ax.set_xticks(x, [LABELS[s] for s in scen], fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=10, color=TXT)
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if "thousand" in title:
            lo = (runs[col].min() / scale) * 0.95
            ax.set_ylim(bottom=lo)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    n_seeds = runs["seed"].nunique()
    fig.suptitle(f"Radial vs small-world: mean of {n_seeds} seeds per bar, error bars = 95% CI",
                 x=0.01, ha="left", fontsize=12, weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)


def plot_contagion(series: pd.DataFrame, out: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, sc in zip(axs, ["cut_static", "cut_profit_rule"]):
        for net, color, lab in [("radial", RAD, "Radial"), ("small_world", SW, "Small-world")]:
            d = series[(series["scenario"] == sc) & (series["network"] == net)]
            g = d.groupby("round")["riding_priority_%"]
            m, lo, hi = g.mean(), g.quantile(0.1), g.quantile(0.9)
            ax.fill_between(m.index, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(m.index, m, color=color, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=lab)
        ax.set_title({"cut_static": "50% cut, VeloGrid does NOT react (contagion only)",
                      "cut_profit_rule": "50% cut, VeloGrid re-optimises (profit rule)"}[sc],
                     loc="left", fontsize=10, color=TXT)
        ax.set_xticks(range(1, 11), [f"R{i}" for i in range(1, 11)])
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("% of priority-zone residents riding")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("How the loss of riders spreads: mean of all seeds, band = 10th-90th percentile",
                 x=0.01, ha="left", fontsize=12, weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--rounds", type=int, default=10)
    a = p.parse_args()
    seeds = list(range(SEED, SEED + a.seeds))
    rows, series = [], []
    total = len(SCENARIOS) * len(NETWORKS) * len(seeds)
    done = 0
    for sc, kw in SCENARIOS.items():
        for net in NETWORKS:
            for seed in seeds:
                city, zones = run_simulation(network=net, rounds=a.rounds, seed=seed, save=False, **kw)
                rows.append({"scenario": sc, "network": net, "seed": seed, **run_metrics(city, zones)})
                series.append(city[["round", "riding_priority_%", "paer_velogrid", "bad_rides"]]
                              .assign(scenario=sc, network=net, seed=seed))
                done += 1
            print(f"  {done}/{total} runs done ({sc}, {net})", flush=True)

    out_dir = Path("outputs/experiments"); out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("outputs/figures"); fig_dir.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    series = pd.concat(series, ignore_index=True)
    summary = summarise(runs)
    runs.to_csv(out_dir / "topology_runs.csv", index=False)
    series.to_csv(out_dir / "topology_series.csv", index=False)
    summary.to_csv(out_dir / "topology_summary.csv", index=False)
    plot_metrics(runs, fig_dir / "topology_metrics.png")
    plot_contagion(series, fig_dir / "topology_contagion.png")

    pd.set_option("display.width", 200)
    show = summary[summary["verdict"] != "no clear difference"].copy()
    for c in ["radial_mean", "small_world_mean", "diff_sw_minus_radial", "ci95_low", "ci95_high"]:
        show[c] = show[c].round(2)
    print("\nClear differences (95% CI of the paired difference excludes 0):")
    print(show[["scenario", "metric", "radial_mean", "small_world_mean",
                "diff_sw_minus_radial", "ci95_low", "ci95_high", "verdict"]].to_string(index=False))
    print(f"\nSaved {out_dir}/topology_runs.csv, topology_summary.csv, topology_series.csv")
    print(f"Saved {fig_dir}/topology_metrics.png, topology_contagion.png")


if __name__ == "__main__":
    main()