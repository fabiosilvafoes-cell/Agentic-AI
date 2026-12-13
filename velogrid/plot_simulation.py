"""
Phase 4 figures for the report (read the CSVs saved by velogrid.run).

  outputs/figures/sim_periphery_cut.png - 50% periphery cut: riders in priority zones,
        VeloGrid PAER and operator switches per round, for 4 model variants
  outputs/figures/sim_shock.png         - shock in round 6: fleets, profits and PAER

First create the runs (from the project root):
  uv run python -m velogrid.run --cut 0.5
  uv run python -m velogrid.run --cut 0.5 --network radial
  uv run python -m velogrid.run --cut 0.5 --guardrail 0.9
  uv run python -m velogrid.run --velogrid static --cut 0.5
  uv run python -m velogrid.run --velogrid static --cut 0.5 --network radial
  uv run python -m velogrid.run --shock-round 6
  uv run python -m velogrid.run --shock-round 6 --guardrail 0.9
Then:  uv run python -m velogrid.plot_simulation
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RUNS = Path("outputs/runs")
OUT = Path("outputs/figures")


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RUNS / name / "city.csv")


def plot_periphery_cut() -> Path:
    variants = {
        "Profit rule, small-world": ("small_world_rules_seed42_cut0.5_shockNone_guardNone_proportional", "#4C78A8", "-"),
        "Profit rule, radial": ("radial_rules_seed42_cut0.5_shockNone_guardNone_proportional", "#4C78A8", "--"),
        "Static (cut kept), small-world": ("small_world_static_seed42_cut0.5_shockNone_guardNone_proportional", "#E8743B", "-"),
        "Static (cut kept), radial": ("radial_static_seed42_cut0.5_shockNone_guardNone_proportional", "#E8743B", "--"),
        "Profit rule + guardrail 0.90": ("small_world_rules_seed42_cut0.5_shockNone_guard0.9_proportional", "#54A24B", "-"),
    }
    panels = [("riding_priority_%", "Residents riding in priority zones (%)"),
              ("paer_velogrid", "VeloGrid PAER"),
              ("switched", "Operator switches per round")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (col, title) in zip(axes, panels):
        for label, (run, colour, style) in variants.items():
            df = load(run)
            ax.plot(df["round"], df[col], color=colour, linestyle=style, marker="o",
                    markersize=3, linewidth=1.8, label=label)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Round")
        ax.grid(alpha=0.25)
    axes[1].axhline(0.90, color="grey", linewidth=1, linestyle=":")
    axes[1].annotate("guardrail threshold 0.90", (10, 0.90), xytext=(0, -14),
                     textcoords="offset points", ha="right", fontsize=8, color="grey")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Stress test: VeloGrid moves 50% of its priority-zone scooters to the centre in round 1",
                 fontsize=12)
    fig.tight_layout()
    path = OUT / "sim_periphery_cut.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_shock() -> Path:
    df = load("small_world_rules_seed42_cut0.0_shock6_guardNone_proportional")
    dg = load("small_world_rules_seed42_cut0.0_shock6_guard0.9_proportional")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(df["round"], df["fleet_velogrid"], color="#4C78A8", marker="o", label="VeloGrid")
    axes[0].plot(df["round"], df["fleet_metromove"], color="#9A9A9A", marker="o", label="MetroMove")
    axes[0].set_title("Scooters on the street", fontsize=11)
    axes[1].plot(df["round"], df["profit_velogrid"], color="#4C78A8", marker="o", label="VeloGrid")
    axes[1].plot(df["round"], df["profit_metromove"], color="#9A9A9A", marker="o", label="MetroMove")
    axes[1].set_title("Monthly profit (EUR)", fontsize=11)
    axes[2].plot(df["round"], df["paer_velogrid"], color="#4C78A8", marker="o", label="No guardrail")
    axes[2].plot(dg["round"], dg["paer_velogrid"], color="#54A24B", marker="o", label="Guardrail 0.90")
    trig = dg[dg["guardrail_triggered"]]
    axes[2].scatter(trig["round"], trig["paer_velogrid"], s=90, facecolors="none",
                    edgecolors="#54A24B", linewidths=1.5, label="Guardrail triggered", zorder=3)
    axes[2].axhline(0.90, color="grey", linewidth=1, linestyle=":")
    axes[2].set_title("VeloGrid PAER", fontsize=11)
    for ax in axes:
        ax.axvline(5.5, color="#E8743B", linewidth=1, linestyle="--")
        ax.set_xlabel("Round")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].annotate("shock", (5.5, axes[0].get_ylim()[1]), xytext=(4, -12),
                     textcoords="offset points", color="#E8743B", fontsize=9)
    fig.suptitle("Shock from round 6: MetroMove's cost falls to 22 EUR and the city cap to 1,150",
                 fontsize=12)
    fig.tight_layout()
    path = OUT / "sim_shock.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for p in (plot_periphery_cut(), plot_shock()):
        print(f"Saved {p}")