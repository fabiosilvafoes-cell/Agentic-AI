"""
Phase 6.1 figure: what VeloGrid did vs what the profit rule would have done in the
same round (the regulator's counterfactual), with the regulator's verdict per round.

  uv run python -m velogrid.plot_regulator --run groq_regulator
  -> outputs/figures/regulator_<run>.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PLAN, CF, GRID, TXT = "#257de0", "#8a8a8a", "#ececec", "#1f1f1f"
VERDICT = {"compliant": ("#0a7d2c", "compliant"), "warning": ("#b25e00", "warning"),
           "violation": ("#c62828", "VIOLATION")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="folder name inside outputs/runs")
    a = p.parse_args()
    city = pd.read_csv(Path("outputs/runs") / a.run / "city.csv")
    r = city["round"]

    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.4))
    panels = [("paer_velogrid", "cf_paer_velogrid", "PAER of VeloGrid"),
              ("profit_velogrid", "cf_profit_velogrid", "VeloGrid profit (EUR)"),
              ("riding_priority_%", "cf_riding_priority_%", "Residents riding in priority zones (%)")]
    for ax, (col, cf, title) in zip(axs, panels):
        ax.plot(r, city[cf], color=CF, lw=2, ls="--", label="Profit rule (counterfactual)")
        ax.plot(r, city[col], color=PLAN, lw=2, marker="o", ms=8, mec="white", mew=2,
                label="What VeloGrid did")
        ax.set_title(title, loc="left", fontsize=10, color=TXT)
        ax.set_xticks(r, [f"R{x}" for x in r])
        ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].axhline(0.90, color="#bdbdbd", lw=1, ls=":")
    axs[0].text(r.iloc[-1] + 0.1, 0.90, "0.90", fontsize=8, color="#6b6b6b", va="center")

    # regulator verdict and claim test under each round
    for x, v, c in zip(r, city["reg_verdict"], city["reg_claim_supported"].fillna("n/a")):
        color, label = VERDICT[v]
        axs[0].annotate(f"{label}\nclaim: {c}", (x, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -34), textcoords="offset points", ha="center", va="top",
                        fontsize=7.5, color=color)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Regulator audit: VeloGrid's decision vs the profit rule in the same round ({a.run})",
                 x=0.01, ha="left", fontsize=12, weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    out = Path("outputs/figures") / f"regulator_{a.run}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()