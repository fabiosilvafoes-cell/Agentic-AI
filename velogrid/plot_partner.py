"""
Phase 6.2 figure: the protection rule at work.
Left: PAER of the Strategist's plan vs PAER after the Managing Partner (threshold line).
Right: cost of equity per round (negative = the correction raised profit).

  uv run python -m velogrid.plot_partner --run groq_partner
  -> outputs/figures/partner_<run>.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PLAN, AFTER, GRID, TXT = "#8a8a8a", "#257de0", "#ececec", "#1f1f1f"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="folder name inside outputs/runs")
    a = p.parse_args()
    folder = Path("outputs/runs") / a.run
    city = pd.read_csv(folder / "city.csv")
    threshold = pd.read_json(folder / "params.json", typ="series").get("paer_threshold", 0.90)
    r = city["round"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3))
    ax1.plot(r, city["mp_paer_plan"], color=PLAN, lw=2, ls="--", marker="o", ms=7,
             mec="white", mew=2, label="Strategist's plan")
    ax1.plot(r, city["paer_velogrid"], color=AFTER, lw=2, marker="o", ms=8, mec="white", mew=2,
             label="After the Managing Partner (on the street)")
    ax1.axhline(threshold, color="#bdbdbd", lw=1, ls=":")
    ax1.text(r.iloc[-1] + 0.15, threshold, f"{threshold:.2f}\nthreshold", fontsize=8,
             color="#6b6b6b", va="center")
    for x, fired in zip(r, city["guardrail_triggered"]):
        if fired:
            ax1.annotate("rule fired", (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -30),
                         textcoords="offset points", ha="center", fontsize=7.5, color="#b25e00")
    ax1.set_title("PAER of VeloGrid (SDG 10 / 11.2 indicator)", loc="left", fontsize=10, color=TXT)

    costs = city["equity_cost_eur"]
    ax2.bar(r, costs, width=0.55, color=["#257de0" if c >= 0 else "#00a888" for c in costs])
    ax2.axhline(0, color="#9a9a9a", lw=1)
    ax2.margins(y=0.15)
    for x, c in zip(r, costs):
        if c:
            ax2.annotate(f"{c:+,.0f}", (x, c), xytext=(0, 4 if c > 0 else -12),
                         textcoords="offset points", ha="center", fontsize=8, color=TXT)
    ax2.set_title("Cost of equity per round (EUR; negative = correction raised profit)",
                  loc="left", fontsize=10, color=TXT)

    for ax in (ax1, ax2):
        ax.set_xticks(r, [f"R{x}" for x in r])
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Protection rule: Managing Partner corrections ({a.run})", x=0.01, ha="left",
                 fontsize=12, weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    out = Path("outputs/figures") / f"partner_{a.run}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()