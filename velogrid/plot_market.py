"""
Phase 3 figures for the report.

  outputs/figures/market_equilibrium.png - zone-level Cournot equilibrium:
        scooters per firm and VeloGrid's margin per scooter in each zone
  outputs/figures/cap_rules_shock.png    - shock scenario: how the fleet-cap rule
        changes each firm's fleet and profit

Run from the project root:  uv run python -m velogrid.plot_market
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from velogrid.config import PRIORITY_ZONES
from velogrid.market import city_equilibrium
from velogrid.rules import regulated_outcome

OUT_DIR = Path("outputs/figures")
BLUE, GREY, ORANGE = "#4C78A8", "#B0B0B0", "#E8743B"


def plot_equilibrium() -> Path:
    eq = city_equilibrium()
    x = range(len(eq))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - 0.2 for i in x], eq["q1"], width=0.4, color=BLUE, label="VeloGrid scooters")
    ax.bar([i + 0.2 for i in x], eq["q2"], width=0.4, color=GREY, label="MetroMove scooters")
    ax.set_ylabel("Scooters in equilibrium")
    ax.set_xticks(list(x))
    labels = [z + ("*" if z in PRIORITY_ZONES else "") for z in eq["zone"]]
    ax.set_xticklabels(labels, rotation=30, ha="right")

    ax2 = ax.twinx()
    ax2.plot(list(x), eq["margin1"], color=ORANGE, marker="o", linewidth=2,
             label="VeloGrid margin per scooter (EUR)")
    ax2.set_ylabel("Margin per scooter (EUR/month)")
    ax2.set_ylim(0, 60)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)
    ax.set_title("Zone-level Cournot equilibrium: margin per scooter falls from 50 EUR "
                 "(Trindade) to 27 EUR (Rio Tinto)\n* equity-priority zone", fontsize=11)
    fig.tight_layout()
    path = OUT_DIR / "market_equilibrium.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_cap_rules() -> Path:
    eq = city_equilibrium(c2=22).set_index("zone")
    results = {}
    for rule, label in [("entrant_only", "Cut VeloGrid only\n(class rule)"),
                        ("proportional", "Proportional cut\n(our rule)")]:
        _, s = regulated_outcome(eq["q1"].to_dict(), eq["q2"].to_dict(),
                                 c2=22, cap=1150, cap_rule=rule)
        results[label] = s

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    labels = list(results)
    for ax, key, title, fmt in [(axes[0], "fleet", "Scooters after the cap", "{:.0f}"),
                                (axes[1], "profit", "Monthly profit (EUR)", "{:,.0f}")]:
        v1 = [results[l][f"{key}1"] for l in labels]
        v2 = [results[l][f"{key}2"] for l in labels]
        x = range(len(labels))
        b1 = ax.bar([i - 0.2 for i in x], v1, width=0.4, color=BLUE, label="VeloGrid")
        b2 = ax.bar([i + 0.2 for i in x], v2, width=0.4, color=GREY, label="MetroMove")
        for bars in (b1, b2):
            for bar in bars:
                ax.annotate(fmt.format(bar.get_height()), (bar.get_x() + bar.get_width() / 2,
                            bar.get_height()), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_title(title, fontsize=11)
        ax.margins(y=0.15)
    axes[0].legend(fontsize=9)
    fig.suptitle("Shock scenario (MetroMove cost 22 EUR, cap 1,150): the cap rule decides who wins",
                 fontsize=11)
    fig.tight_layout()
    path = OUT_DIR / "cap_rules_shock.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for p in (plot_equilibrium(), plot_cap_rules()):
        print(f"Saved {p}")