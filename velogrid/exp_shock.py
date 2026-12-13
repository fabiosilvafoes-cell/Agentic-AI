"""
Phase 7.3 - External shock: a subsidy for MetroMove.

The shock (from round 6 of 10): the city subsidises MetroMove, so its marginal cost per
scooter drops from 45 to 22 EUR, and the city tightens the fleet cap from 1,400 to 1,150.
No cut in the periphery here, so the effect of the shock is seen on its own.
All runs use deterministic firms (no LLM) and 30 seeds; the LLM pipeline under the same
shock was run in Phase 7.2.

Three questions
  A. DECOMPOSITION - which part of the shock does what?
       no shock | subsidy only | tighter cap only | subsidy + cap (full shock)
  B. SUBSIDY SIZE - MetroMove's cost from 45 (no subsidy) down to 15 EUR, cap unchanged
  C. RESPONSES to the full shock - how VeloGrid's strategy and the city rules matter:
       VeloGrid never adapts | profit rule | profit rule + protection rule (PAER >= 0.90)
       | profit rule + protection rule with the class "entrant_only" cap rule

For every run: averages over rounds 1-5 (before) and 6-10 (after) and the change.

  uv run python -m velogrid.exp_shock               (30 seeds, about 1-2 minutes)
Outputs: outputs/experiments/shock_runs.csv, shock_summary.csv, shock_series.csv
         outputs/figures/shock_decomposition.png, shock_subsidy_sweep.png, shock_responses.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from velogrid.config import C2, FLEET_CAP, SEED, SHOCK_C2, SHOCK_CAP
from velogrid.firms import VeloGridRules, VeloGridStatic
from velogrid.run import run_simulation

SHOCK_ROUND, ROUNDS = 6, 10
TXT, GRID = "#1f1f1f", "#ececec"
C = ["#257de0", "#f47230", "#00a888", "#b25e00"]

PART_A = {
    "No shock":          dict(shock_round=None),
    "Subsidy only":      dict(shock_round=SHOCK_ROUND, shock_c2=SHOCK_C2, shock_cap=None),
    "Tighter cap only":  dict(shock_round=SHOCK_ROUND, shock_c2=C2, shock_cap=SHOCK_CAP),
    "Subsidy + cap":     dict(shock_round=SHOCK_ROUND, shock_c2=SHOCK_C2, shock_cap=SHOCK_CAP),
}
PART_B_COSTS = [45, 40, 35, 30, 22, 15]
PART_C = {
    "VeloGrid never adapts":        dict(velogrid_cls=VeloGridStatic),
    "Profit rule":                  dict(velogrid_cls=VeloGridRules),
    "Profit rule + protection":     dict(velogrid_cls=VeloGridRules, paer_threshold=0.90),
    "Protection + entrant-only cap": dict(velogrid_cls=VeloGridRules, paer_threshold=0.90,
                                          cap_rule="entrant_only"),
}


def metrics(city: pd.DataFrame, zones: pd.DataFrame) -> dict:
    city = city.copy()
    city["share_velogrid"] = 100 * city["fleet_velogrid"] / (city["fleet_velogrid"] + city["fleet_metromove"])
    hhi = zones.groupby("round")["hhi"].max()
    city["hhi_max"] = city["round"].map(hhi)
    out = {}
    cols = {"profit_velogrid": "vg_profit", "profit_metromove": "mm_profit",
            "consumer_surplus": "consumer_surplus", "fleet_velogrid": "vg_fleet",
            "fleet_metromove": "mm_fleet", "share_velogrid": "vg_share_%",
            "paer_velogrid": "paer_velogrid", "paer_market": "paer_market",
            "riding_%": "riding_%", "riding_priority_%": "riding_priority_%",
            "bad_rides": "bad_rides", "hhi_max": "hhi_max"}
    before, after = city[city["round"] < SHOCK_ROUND], city[city["round"] >= SHOCK_ROUND]
    for c, name in cols.items():
        out[f"{name}_before"] = before[c].mean()
        out[f"{name}_after"] = after[c].mean()
        out[f"{name}_change"] = out[f"{name}_after"] - out[f"{name}_before"]
    out["guardrail_rounds_after"] = int(after["guardrail_triggered"].sum())
    out["equity_cost_after"] = after["equity_cost_eur"].sum()
    out["cap_binding_rounds_after"] = int(after["cap_binding"].sum())
    out["dominated_zone_rounds"] = int((city["zones_dominated"] > 0).sum())
    out["predatory_flags"] = int(city["predatory_flags"].sum())
    return out


def run_all(seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, series = [], []

    def one(part, scenario, kw, seed, **extra):
        city, zones = run_simulation(rounds=ROUNDS, seed=seed, save=False, **kw)
        rows.append({"part": part, "scenario": scenario, "seed": seed, **extra, **metrics(city, zones)})
        series.append(city[["round", "fleet_velogrid", "fleet_metromove", "profit_velogrid",
                            "profit_metromove", "paer_velogrid", "paer_market", "consumer_surplus",
                            "riding_priority_%", "bad_rides", "guardrail_triggered"]]
                      .assign(part=part, scenario=scenario, seed=seed, **extra))

    for name, kw in PART_A.items():
        for s in seeds:
            one("A", name, dict(velogrid_cls=VeloGridRules, paer_threshold=0.90, **kw), s)
        print(f"  A. {name}: done", flush=True)
    for c2 in PART_B_COSTS:
        for s in seeds:
            kw = dict(velogrid_cls=VeloGridRules, paer_threshold=0.90, shock_round=SHOCK_ROUND,
                      shock_c2=float(c2), shock_cap=None)
            one("B", f"MetroMove cost {c2}", kw, s, metromove_cost=c2, subsidy_eur=C2 - c2)
        print(f"  B. MetroMove cost {c2} EUR: done", flush=True)
    for name, kw in PART_C.items():
        for s in seeds:
            one("C", name, dict(shock_round=SHOCK_ROUND, **kw), s)
        print(f"  C. {name}: done", flush=True)
    return pd.DataFrame(rows), pd.concat(series, ignore_index=True)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in runs.columns if c.endswith(("_before", "_after", "_change"))
            or c in ("guardrail_rounds_after", "equity_cost_after", "cap_binding_rounds_after",
                     "dominated_zone_rounds", "predatory_flags")]
    return runs.groupby(["part", "scenario"], sort=False)[keep].mean().reset_index()


# ---------------------------------------------------------------------------------
def plot_decomposition(summ: pd.DataFrame, out: Path) -> None:
    a = summ[summ["part"] == "A"].set_index("scenario").loc[list(PART_A)]
    pct = lambda m: 100 * a[f"{m}_change"] / a[f"{m}_before"]
    panels = [("VeloGrid profit per round", pct("vg_profit"), "%"),
              ("MetroMove profit per round", pct("mm_profit"), "%"),
              ("Consumer surplus per round", pct("consumer_surplus"), "%"),
              ("VeloGrid share of scooters", a["vg_share_%_change"], " pts")]
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    y = np.arange(len(a))[::-1]
    for ax, (title, vals, unit) in zip(axs, panels):
        ax.barh(y, vals, color=["#b0b0b0", C[0], C[1], C[2]], height=0.6)
        ax.axvline(0, color="#9a9a9a", lw=1)
        for yi, v in zip(y, vals):
            ax.annotate(f"{v:+.1f}{unit}", (v, yi), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", va="center", ha="left" if v >= 0 else "right",
                        fontsize=8.5, color=TXT)
        lo, hi = min(vals.min(), 0), max(vals.max(), 0)
        pad = 0.35 * (hi - lo or 1)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(title, loc="left", fontsize=10, color=TXT)
        ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_yticks(y, a.index)
    fig.suptitle("Which part of the shock does what? Change after round 6 vs rounds 1-5 "
                 "(profit rule + protection, mean of all seeds)", x=0.01, ha="left", fontsize=12,
                 weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)


def plot_sweep(runs: pd.DataFrame, out: Path) -> None:
    b = runs[runs["part"] == "B"].groupby("subsidy_eur").mean(numeric_only=True).sort_index()
    x = b.index
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
    ax = axs[0]
    ax.plot(x, b["vg_profit_after"] / 1000, color=C[0], lw=2, marker="o", ms=7, mec="white", mew=1.5, label="VeloGrid")
    ax.plot(x, b["mm_profit_after"] / 1000, color=C[1], lw=2, marker="s", ms=7, mec="white", mew=1.5, label="MetroMove")
    ax.set_title("Profit per round after the subsidy (thousand EUR)", loc="left", fontsize=10, color=TXT)
    ax.legend(frameon=False, fontsize=9)
    ax = axs[1]
    ax.plot(x, b["vg_share_%_after"], color=C[0], lw=2, marker="o", ms=7, mec="white", mew=1.5)
    ax.axhline(50, color="#bdbdbd", lw=1, ls=":")
    ax.set_title("VeloGrid share of scooters on the street (%)", loc="left", fontsize=10, color=TXT)
    ax = axs[2]
    ax.plot(x, b["consumer_surplus_after"] / 1000, color=C[2], lw=2, marker="o", ms=7, mec="white", mew=1.5)
    ax.set_title("Consumer surplus per round (thousand EUR)", loc="left", fontsize=10, color=TXT)
    for ax in axs:
        ax.set_xticks(x, [f"{int(v)}\n(cost {int(C2 - v)})" for v in x], fontsize=8.5)
        ax.set_xlabel("Subsidy to MetroMove (EUR per scooter)", fontsize=9)
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("How big must a subsidy be to change the market? (cap unchanged, mean of all seeds)",
                 x=0.01, ha="left", fontsize=12, weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)


def plot_responses(series: pd.DataFrame, out: Path) -> None:
    s = series[series["part"] == "C"]
    panels = [("fleet_velogrid", "VeloGrid scooters on the street"),
              ("profit_velogrid", "VeloGrid profit (EUR)"),
              ("profit_metromove", "MetroMove profit (EUR)"),
              ("paer_velogrid", "PAER of VeloGrid")]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.3))
    for ax, (col, title) in zip(axs, panels):
        for k, name in enumerate(PART_C):
            m = s[s["scenario"] == name].groupby("round")[col].mean()
            ax.plot(m.index, m, color=C[k], lw=2, marker="o", ms=5, mec="white", mew=1.2, label=name)
        ax.axvspan(SHOCK_ROUND - 0.5, ROUNDS + 0.5, color="#f4f4f4", zorder=0)
        ax.text(SHOCK_ROUND - 0.3, ax.get_ylim()[1], "shock", fontsize=8, color="#6b6b6b", va="top")
        if col == "paer_velogrid":
            ax.axhline(0.90, color="#bdbdbd", lw=1, ls=":")
        ax.set_title(title, loc="left", fontsize=10, color=TXT)
        ax.set_xticks(range(1, ROUNDS + 1))
        ax.set_xlim(0.5, ROUNDS + 0.5)
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Full shock from round 6 (subsidy + tighter cap): how VeloGrid's strategy and the city "
                 "rules respond (mean of all seeds)", x=0.01, ha="left", fontsize=12, weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=30)
    a = p.parse_args()
    seeds = list(range(SEED, SEED + a.seeds))
    runs, series = run_all(seeds)
    summ = summarise(runs)
    od, fd = Path("outputs/experiments"), Path("outputs/figures")
    od.mkdir(parents=True, exist_ok=True); fd.mkdir(parents=True, exist_ok=True)
    runs.to_csv(od / "shock_runs.csv", index=False)
    series.to_csv(od / "shock_series.csv", index=False)
    summ.to_csv(od / "shock_summary.csv", index=False)
    plot_decomposition(summ, fd / "shock_decomposition.png")
    plot_sweep(runs, fd / "shock_subsidy_sweep.png")
    plot_responses(series, fd / "shock_responses.png")

    pd.set_option("display.width", 220)
    show = ["vg_profit", "mm_profit", "consumer_surplus", "vg_share_%", "paer_velogrid", "paer_market",
            "riding_priority_%", "bad_rides", "hhi_max"]
    t = summ[["part", "scenario"]].copy()
    for m in show:
        t[m] = summ[f"{m}_after"].round(2 if "paer" in m else 1)
    t["guard_rounds"] = summ["guardrail_rounds_after"].round(1)
    t["equity_cost"] = summ["equity_cost_after"].round(0)
    t["cap_rounds"] = summ["cap_binding_rounds_after"].round(1)
    t["dominance"] = summ["dominated_zone_rounds"].round(1)
    t["predatory"] = summ["predatory_flags"].round(1)
    print("\nAVERAGE PER ROUND AFTER THE SHOCK (rounds 6-10), mean of all seeds:")
    print(t.to_string(index=False))
    ch = summ[summ["part"] == "A"][["scenario"]].copy()
    for m in ["vg_profit", "mm_profit", "consumer_surplus"]:
        ch[f"{m} %"] = (100 * summ[f"{m}_change"] / summ[f"{m}_before"]).round(1)
    ch["vg_share pts"] = summ.loc[summ["part"] == "A", "vg_share_%_change"].round(1)
    print("\nA. CHANGE AFTER vs BEFORE ROUND 6:")
    print(ch.to_string(index=False))
    print(f"\nSaved {od}/shock_*.csv and {fd}/shock_decomposition.png, shock_subsidy_sweep.png, "
          f"shock_responses.png")


if __name__ == "__main__":
    main()