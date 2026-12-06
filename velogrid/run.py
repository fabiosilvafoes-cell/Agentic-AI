"""
Phase 4.3 - Run one simulation and save all its data.

Examples (from the project root):
  uv run python -m velogrid.run
  uv run python -m velogrid.run --network radial --rounds 15 --seed 7
  uv run python -m velogrid.run --cut 0.5 --guardrail 0.90
  uv run python -m velogrid.run --shock-round 6 --cap-rule entrant_only

Each run is saved in outputs/runs/<run name>/:
  city.csv    one row per round  (fleets, profits, PAER, riders, guardrail...)
  zones.csv   one row per round and zone (demand, scooters, price, waits, churn...)
  params.json the settings used, so every result can be reproduced
"""
import argparse
import json
from pathlib import Path

from velogrid.config import ROUNDS, SEED
from velogrid.model import CityModel


def run_simulation(network: str = "small_world", rounds: int = ROUNDS, seed: int = SEED,
                   cut_fraction: float = 0.0, shock_round: int | None = None,
                   paer_threshold: float | None = None, cap_rule: str = "proportional",
                   name: str | None = None, out_dir: str = "outputs/runs",
                   save: bool = True, **model_kwargs):
    """Run one simulation; return (city, zones) tables and save them if asked."""
    model = CityModel(network=network, seed=seed, cut_fraction=cut_fraction,
                      shock_round=shock_round, paer_threshold=paer_threshold,
                      cap_rule=cap_rule, **model_kwargs)
    for _ in range(rounds):
        model.step()
    city, zones = model.results()

    if save:
        name = name or (f"{network}_seed{seed}_cut{cut_fraction}"
                        f"_shock{shock_round}_guard{paer_threshold}_{cap_rule}")
        folder = Path(out_dir) / name
        folder.mkdir(parents=True, exist_ok=True)
        city.to_csv(folder / "city.csv", index=False)
        zones.to_csv(folder / "zones.csv", index=False)
        (folder / "params.json").write_text(json.dumps({**model.params, "rounds": rounds},
                                                       indent=2))
        print(f"Saved {folder}/  (city.csv, zones.csv, params.json)")
    return city, zones


def main() -> None:
    p = argparse.ArgumentParser(description="Run one VeloGrid vs MetroMove simulation.")
    p.add_argument("--network", choices=["small_world", "radial"], default="small_world")
    p.add_argument("--rounds", type=int, default=ROUNDS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--cut", type=float, default=0.0,
                   help="share of priority-zone scooters moved to the centre in round 1")
    p.add_argument("--shock-round", type=int, default=None,
                   help="round when MetroMove's cost drops to 22 and the cap to 1,150")
    p.add_argument("--guardrail", type=float, default=None,
                   help="PAER threshold for the equity guardrail (e.g. 0.90); off if omitted")
    p.add_argument("--cap-rule", choices=["proportional", "entrant_only"], default="proportional")
    p.add_argument("--name", default=None, help="folder name for the results")
    a = p.parse_args()

    city, _ = run_simulation(a.network, a.rounds, a.seed, a.cut, a.shock_round,
                             a.guardrail, a.cap_rule, a.name)
    cols = ["round", "fleet_velogrid", "fleet_metromove", "profit_velogrid",
            "profit_metromove", "paer_velogrid", "paer_market", "riding_%",
            "riding_priority_%", "consumer_surplus", "guardrail_triggered", "cap_binding"]
    print(city[cols].to_string(index=False))


if __name__ == "__main__":
    main()