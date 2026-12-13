"""
Phase 7.2 - Multi-run agentic consistency: the same pipeline, the same inputs, N runs.

The full pipeline (LLM Strategist + Regulator + Managing Partner with the protection rule)
is run N times (default 3) with IDENTICAL inputs: same network, seed, scenario and
prompts. The simulation is deterministic given the decisions, so every difference between
runs comes from the LLM.

Default scenario (10 rounds, T >= 10): 50% cut of VeloGrid's priority-zone scooters in
round 1 AND MetroMove cost shock from round 6, so the agents face two different
disruptions in one season.

What is measured
  Decision stability   per round: (total_fleet, shift) chosen in each run; share of runs that
                       agree with the most common choice; number of distinct choices;
                       overall: pairwise agreement (same decision in the same round);
                       share of decisions equal to the profit rule (750, +0%)
  Reflection stability agreement of the self-assessment and of the next intention
  Governance stability agreement of the Regulator's verdict / claim test / escalation and
                       of the rounds in which the protection rule fired
  Outcome stability    mean, standard deviation and coefficient of variation of profit,
                       lowest PAER, priority riders, bad rides
  Reliability          JSON validity (first attempt and overall) and fallbacks per agent;
                       number accuracy: Partner number errors corrected, Regulator overrides,
                       Strategist citing the expected profit / PAER of the option it chose;
                       tokens and waiting time per call

  uv run python -m velogrid.exp_consistency run              (3 Groq runs, ~10-12 min each)
  uv run python -m velogrid.exp_consistency run --llm mock   (offline test)
  uv run python -m velogrid.exp_consistency analyse          (tables + figures)

Groq free tier: one 10-round run uses ~40-45k tokens; the daily limit is ~200k, so do at
most 3-4 runs per day. Runs that already finished are skipped, so an interrupted batch
can be resumed with the same command.
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from velogrid.agentic import VeloGridAgentic
from velogrid.config import PAER_DEFAULT, SEED
from velogrid.llm import MockLLM
from velogrid.run import run_simulation

RUNS_DIR = Path("outputs/runs")
OUT_DIR = Path("outputs/experiments")
FIG_DIR = Path("outputs/figures")
DECISION_RE = re.compile(r"\[total (\d+), shift ([+-]?\d+)%\]")
TXT, GRID = "#1f1f1f", "#ececec"
RUN_COLORS = ["#257de0", "#f47230", "#00a888", "#b25e00", "#7a5af8"]


def run_name(prefix: str, network: str, i: int) -> str:
    return f"{prefix}_{network}_run{i}"


# ---------------------------------------------------------------------------------
# 1. RUN
# ---------------------------------------------------------------------------------
def do_runs(a) -> None:
    for net in a.networks:
        for i in range(1, a.n + 1):
            name = run_name(a.prefix, net, i)
            city_file = RUNS_DIR / name / "city.csv"
            if city_file.exists() and len(pd.read_csv(city_file)) == a.rounds:
                print(f"== {name}: already done, skipped")
                continue
            print(f"== {name}: running {a.rounds} rounds ({a.llm})", flush=True)
            kw = {"llm": MockLLM()} if a.llm == "mock" else {}
            run_simulation(network=net, rounds=a.rounds, seed=a.seed, cut_fraction=a.cut,
                           shock_round=a.shock_round, paer_threshold=a.threshold, name=name,
                           velogrid_cls=VeloGridAgentic,
                           velogrid_kwargs={"info": "v2", "backend": "crewai", **kw},
                           regulator=True, regulator_kwargs={"backend": "crewai", **kw,
                                                             "threshold": a.threshold},
                           partner=True, partner_kwargs={"backend": "crewai", **kw,
                                                         "threshold": a.threshold})


# ---------------------------------------------------------------------------------
# 2. ANALYSE
# ---------------------------------------------------------------------------------
def load_run(folder: Path) -> dict:
    j = lambda f: json.loads((folder / f).read_text(encoding="utf-8")) if (folder / f).exists() else []
    return {"city": pd.read_csv(folder / "city.csv"), "memory": j("memory.json"),
            "strategist_log": j("llm_log.json"), "regulator": j("regulator.json"),
            "regulator_log": j("regulator_llm_log.json"), "partner": j("partner.json"),
            "partner_log": j("partner_llm_log.json")}


def decisions_table(run: str, network: str, d: dict) -> pd.DataFrame:
    rows = []
    city = d["city"].set_index("round")
    reg = {r["round"]: r for r in d["regulator"]}
    mp = {g["round"]: g for g in d["partner"]}
    for m in d["memory"]:
        r = m["round"]
        rationale = m.get("rationale") or ""
        hit = DECISION_RE.search(rationale)
        lesson = m.get("lesson") or ""
        assess = re.match(r"\[(good|mixed|bad)\]", lesson)
        nums = [float(x.replace(",", "")) for x in re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{4,}", rationale)]
        paers = [float(x) for x in re.findall(r"PAER[^0-9]{0,12}(\d\.\d+)", rationale)]
        exp = m.get("expected_profit")
        plan_paer = mp.get(r, {}).get("paer_before")
        rows.append({
            "network": network, "run": run, "round": r,
            "decided": hit is not None,
            "fallback": rationale.startswith("FALLBACK"),
            "total_fleet": int(hit.group(1)) if hit else np.nan,
            "shift_pct": int(hit.group(2)) if hit else np.nan,
            "decision": f"{hit.group(1)}/{int(hit.group(2)):+d}%" if hit else ("fallback" if rationale.startswith("FALLBACK") else "initial"),
            "assessment": assess.group(1) if assess else None,
            "cites_profit": bool(nums),
            "profit_cited_ok": (any(abs(n - exp) <= 1.0 for n in nums) if nums and exp else None),
            "cites_paer": bool(paers),
            "paer_cited_ok": (any(abs(p - plan_paer) <= 0.011 for p in paers) if paers and plan_paer is not None else None),
            "reg_verdict": reg.get(r, {}).get("verdict"),
            "reg_claim": reg.get(r, {}).get("claim_supported"),
            "reg_escalate": reg.get(r, {}).get("escalate_to_partner"),
            "rule_fired": mp.get(r, {}).get("triggered"),
            "profit_velogrid": city.loc[r, "profit_velogrid"],
            "paer_velogrid": city.loc[r, "paer_velogrid"],
            "riding_priority_%": city.loc[r, "riding_priority_%"],
            "bad_rides": city.loc[r, "bad_rides"],
        })
    # next intention = adjust_next of the reflection (from the strategist log)
    refl = [e for e in d["strategist_log"] if e.get("schema") == "Reflection" and e.get("valid")]
    df = pd.DataFrame(rows)
    intents = []
    for e in refl:
        m_ = re.search(r'"adjust_next"\s*:\s*"(\w+)"', e.get("raw", ""))
        intents.append(m_.group(1) if m_ else None)
    df["intention"] = (intents + [None] * len(df))[:len(df)]
    return df


def agreement(values: list) -> tuple[float, int, str]:
    """Share of runs agreeing with the most common value, number of distinct values, mode."""
    v = [x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return np.nan, 0, ""
    s = pd.Series(v).astype(str)
    mode = s.mode().iloc[0]
    return (s == mode).mean(), s.nunique(), mode


def pairwise(df: pd.DataFrame, col: str) -> float:
    runs = sorted(df["run"].unique())
    if len(runs) < 2:
        return np.nan
    w = df.pivot(index="round", columns="run", values=col)
    return float(np.mean([(w[a].astype(str) == w[b].astype(str)).mean()
                          for a, b in itertools.combinations(runs, 2)]))


def reliability(run: str, network: str, d: dict) -> list[dict]:
    rows = []
    for agent, log in [("Strategist", d["strategist_log"]), ("Regulator", d["regulator_log"]),
                       ("Managing Partner", d["partner_log"])]:
        if not log:
            rows.append({"network": network, "run": run, "agent": agent, "calls": 0})
            continue
        df = pd.DataFrame(log)
        steps = df[df["attempt"] == 1]
        valid_steps = df[df["valid"]].shape[0]
        tok = df["tokens"].dropna() if "tokens" in df else pd.Series(dtype=object)
        rows.append({
            "network": network, "run": run, "agent": agent,
            "calls": len(df), "steps": len(steps),
            "valid_first_attempt_%": 100 * steps["valid"].mean(),
            "valid_overall_%": 100 * valid_steps / max(len(steps), 1),
            "failed_steps": len(steps) - valid_steps,
            "prompt_tokens_mean": np.mean([t["prompt"] for t in tok]) if len(tok) else np.nan,
            "completion_tokens_mean": np.mean([t["completion"] for t in tok]) if len(tok) else np.nan,
            "waited_s_total": df["waited_s"].sum(),
        })
    return rows


def do_analyse(a) -> None:
    frames, rel, extra = [], [], []
    for net in a.networks:
        folders = sorted(RUNS_DIR.glob(f"{a.prefix}_{net}_run*"))
        for f in folders:
            d = load_run(f)
            run = f.name.rsplit("_", 1)[-1]
            frames.append(decisions_table(run, net, d))
            rel += reliability(run, net, d)
            extra.append({"network": net, "run": run,
                          "partner_number_errors": sum(len((g.get("brief") or {}).get("number_errors", []))
                                                       for g in d["partner"]),
                          "regulator_overrides": sum(("override" in r) + ("override_claim" in r)
                                                     for r in d["regulator"])})
    if not frames:
        print(f"No runs found in {RUNS_DIR} with prefix '{a.prefix}'. Run first.")
        return
    dec = pd.concat(frames, ignore_index=True)
    rel = pd.DataFrame(rel)
    extra = pd.DataFrame(extra)
    OUT_DIR.mkdir(parents=True, exist_ok=True); FIG_DIR.mkdir(parents=True, exist_ok=True)
    dec.to_csv(OUT_DIR / f"{a.prefix}_decisions.csv", index=False)
    rel.to_csv(OUT_DIR / f"{a.prefix}_reliability.csv", index=False)

    per_round, summary = [], []
    for net, g in dec.groupby("network"):
        n_runs = g["run"].nunique()
        decided = g[g["decided"] | g["fallback"]]
        for r, gr in g.groupby("round"):
            ag, nd, mode = agreement(gr["decision"].tolist())
            per_round.append({"network": net, "round": r, "decisions": " | ".join(gr["decision"]),
                              "agreement_%": 100 * ag, "distinct": nd, "most_common": mode,
                              "shift_sd": gr["shift_pct"].std(ddof=1) if gr["shift_pct"].notna().sum() > 1 else np.nan,
                              "verdicts": " | ".join(map(str, gr["reg_verdict"])),
                              "rule_fired": " | ".join(map(str, gr["rule_fired"]))})
        tot = g.groupby("run").agg(profit=("profit_velogrid", "sum"), paer_min=("paer_velogrid", "min"),
                                   riding_min=("riding_priority_%", "min"), bad=("bad_rides", "sum"))
        cv = lambda s: 100 * s.std(ddof=1) / s.mean() if len(s) > 1 and s.mean() else np.nan
        dg = decided.copy()
        summary.append({
            "network": net, "runs": n_runs, "rounds": g["round"].max(),
            "decision_agreement_%": 100 * np.nanmean([agreement(x["decision"].tolist())[0]
                                                       for _, x in dg.groupby("round")]),
            "pairwise_same_decision_%": 100 * pairwise(dg, "decision"),
            "rounds_all_runs_agree_%": 100 * np.mean([agreement(x["decision"].tolist())[1] == 1
                                                       for _, x in dg.groupby("round")]),
            "decisions_equal_profit_rule_%": 100 * (dg["decision"] == "750/+0%").mean(),
            "distinct_decisions_used": dg["decision"].nunique(),
            "shift_sd_mean": np.nanmean([x["shift_pct"].std(ddof=1) for _, x in dg.groupby("round")]),
            "assessment_agreement_%": 100 * pairwise(g, "assessment"),
            "intention_agreement_%": 100 * pairwise(g, "intention"),
            "regulator_verdict_agreement_%": 100 * pairwise(g, "reg_verdict"),
            "regulator_claim_agreement_%": 100 * pairwise(g, "reg_claim"),
            "escalation_agreement_%": 100 * pairwise(g, "reg_escalate"),
            "rule_fired_agreement_%": 100 * pairwise(g, "rule_fired"),
            "profit_mean": tot["profit"].mean(), "profit_sd": tot["profit"].std(ddof=1),
            "profit_cv_%": cv(tot["profit"]),
            "paer_min_mean": tot["paer_min"].mean(), "paer_min_sd": tot["paer_min"].std(ddof=1),
            "riding_min_mean": tot["riding_min"].mean(),
            "bad_rides_mean": tot["bad"].mean(), "bad_rides_sd": tot["bad"].std(ddof=1),
            "fallbacks": int(g["fallback"].sum()),
            "profit_cited_correct_%": 100 * dg["profit_cited_ok"].dropna().astype(float).mean(),
            "paer_cited_correct_%": 100 * dg["paer_cited_ok"].dropna().astype(float).mean(),
            "partner_number_errors": int(extra[extra["network"] == net]["partner_number_errors"].sum()),
            "regulator_overrides": int(extra[extra["network"] == net]["regulator_overrides"].sum()),
        })
    per_round = pd.DataFrame(per_round)
    summary = pd.DataFrame(summary)
    per_round.to_csv(OUT_DIR / f"{a.prefix}_per_round.csv", index=False)
    summary.to_csv(OUT_DIR / f"{a.prefix}_summary.csv", index=False)
    rel_sum = rel.groupby(["network", "agent"]).agg(
        calls=("calls", "sum"), steps=("steps", "sum"),
        valid_first_attempt_pct=("valid_first_attempt_%", "mean"),
        valid_overall_pct=("valid_overall_%", "mean"), failed_steps=("failed_steps", "sum"),
        prompt_tokens=("prompt_tokens_mean", "mean"), completion_tokens=("completion_tokens_mean", "mean"),
        waited_s=("waited_s_total", "sum")).reset_index()
    rel_sum.to_csv(OUT_DIR / f"{a.prefix}_reliability_summary.csv", index=False)

    plot_decisions(dec, FIG_DIR / f"{a.prefix}_decisions.png")
    plot_outcomes(dec, FIG_DIR / f"{a.prefix}_outcomes.png")

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("\nDECISIONS PER ROUND (one entry per run):")
    print(per_round[["network", "round", "decisions", "agreement_%", "distinct", "verdicts",
                     "rule_fired"]].round(1).to_string(index=False))
    print("\nSTABILITY SUMMARY:")
    print(summary.round(2).T.to_string(header=False))
    print("\nRELIABILITY PER AGENT:")
    print(rel_sum.round(1).to_string(index=False))
    print(f"\nSaved {OUT_DIR}/{a.prefix}_*.csv and {FIG_DIR}/{a.prefix}_decisions.png, _outcomes.png")


def plot_decisions(dec: pd.DataFrame, out: Path) -> None:
    nets = list(dec["network"].unique())
    cmap = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f59a9a", "#c62828"])
    fig, axs = plt.subplots(len(nets), 1, figsize=(11, 1.1 + 1.0 * dec["run"].nunique() * len(nets)),
                            squeeze=False)
    for ax, net in zip(axs[:, 0], nets):
        g = dec[dec["network"] == net]
        w = g.pivot(index="run", columns="round", values="shift_pct")
        lab = g.pivot(index="run", columns="round", values="decision")
        fired = g.pivot(index="run", columns="round", values="rule_fired")
        ax.imshow(w.fillna(0).values, cmap=cmap, norm=TwoSlopeNorm(vcenter=0, vmin=-50, vmax=50), aspect="auto")
        for i in range(w.shape[0]):
            for j in range(w.shape[1]):
                v, l = w.iloc[i, j], lab.iloc[i, j]
                txt = "init" if l == "initial" else ("FB" if l == "fallback" else
                      (f"{int(v):+d}%" if v else "0%") + ("" if l.startswith("750/") else f"\n{l.split('/')[0]}"))
                if fired.iloc[i, j] is True or fired.iloc[i, j] == True:  # noqa: E712
                    txt += " *"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                        color="white" if (not np.isnan(v) and abs(v) >= 30) else TXT)
        ax.set_xticks(range(w.shape[1]), [f"R{c}" for c in w.columns])
        ax.set_yticks(range(w.shape[0]), [r.replace("run", "Run ") for r in w.index])
        ax.set_xticks(np.arange(-.5, w.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-.5, w.shape[0], 1), minor=True)
        ax.grid(which="minor", color="white", lw=3); ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{net.replace('_', '-')} network: priority shift chosen per round "
                     f"(total 750 unless shown; * = protection rule fired)", loc="left", fontsize=10, color=TXT)
    fig.suptitle("Decision stability: the same pipeline and inputs, run several times",
                 x=0.01, ha="left", fontsize=12, weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)


def plot_outcomes(dec: pd.DataFrame, out: Path) -> None:
    nets = list(dec["network"].unique())
    panels = [("paer_velogrid", "PAER of VeloGrid"), ("profit_velogrid", "VeloGrid profit (EUR)"),
              ("bad_rides", "Bad rides")]
    fig, axs = plt.subplots(len(nets), 3, figsize=(14, 3.9 * len(nets)), squeeze=False)
    for row, net in enumerate(nets):
        g = dec[dec["network"] == net]
        for col, (c, title) in enumerate(panels):
            ax = axs[row, col]
            for k, (run, gr) in enumerate(g.groupby("run")):
                ax.plot(gr["round"], gr[c], color=RUN_COLORS[k % len(RUN_COLORS)], lw=2, marker="o",
                        ms=6, mec="white", mew=1.5, label=run.replace("run", "Run "))
            if c == "paer_velogrid":
                ax.axhline(PAER_DEFAULT, color="#bdbdbd", lw=1, ls=":")
            ax.set_title(f"{title} - {net.replace('_', '-')}", loc="left", fontsize=10, color=TXT)
            ax.set_xticks(sorted(g["round"].unique()))
            ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Outcome stability across runs (same inputs)", x=0.01, ha="left", fontsize=12,
                 weight="bold", color=TXT)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "analyse"])
    p.add_argument("--n", type=int, default=3, help="runs per network")
    p.add_argument("--networks", nargs="+", default=["small_world"], choices=["small_world", "radial"])
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--cut", type=float, default=0.5)
    p.add_argument("--shock-round", type=int, default=6)
    p.add_argument("--threshold", type=float, default=PAER_DEFAULT)
    p.add_argument("--llm", choices=["groq", "mock"], default="groq")
    p.add_argument("--prefix", default=None, help="run-folder prefix (default: consistency, or mockcons for --llm mock)")
    a = p.parse_args()
    if a.prefix is None:
        a.prefix = "mockcons" if a.llm == "mock" else "consistency"
    do_runs(a) if a.mode == "run" else do_analyse(a)


if __name__ == "__main__":
    main()