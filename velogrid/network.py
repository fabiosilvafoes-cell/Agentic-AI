"""
Phase 2.1 - The city transit network (NetworkX).

Two graphs with the SAME 10 zones (nodes) and DIFFERENT links (edges):
  * radial      : hub-and-spoke, every zone linked only to Trindade (sparse)
  * small_world : each zone linked to its k nearest zones, then a few links
                  rewired at random (dense, with shortcuts)

Every edge carries two weights:
  * distance_km : straight-line distance between the zones (haversine formula)
  * travel_min  : time to ride that distance on a scooter

Phase 2.3 - SNA metrics for each network, saved as CSV in outputs/.

Run from the project root:  uv run python -m velogrid.network
"""
import math
import random
from pathlib import Path

import networkx as nx
import pandas as pd

from velogrid.config import (
    HUB, SCOOTER_SPEED_KMH, SEED, SMALL_WORLD_K, SMALL_WORLD_P, ZONES,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Straight-line distance in km between two points on Earth."""
    r = 6371.0  # Earth radius in km
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_nodes(G: nx.Graph) -> nx.Graph:
    """Add the 10 zones as nodes, with their attributes from config.py."""
    for name, (zone_type, demand_a, priority, lat, lon) in ZONES.items():
        G.add_node(name, zone_type=zone_type, demand_a=demand_a,
                   priority=priority, lat=lat, lon=lon)
    return G


def add_link(G: nx.Graph, u: str, v: str) -> None:
    """Add an edge between two zones with its distance and travel time."""
    d = haversine_km(G.nodes[u]["lat"], G.nodes[u]["lon"],
                     G.nodes[v]["lat"], G.nodes[v]["lon"])
    G.add_edge(u, v, distance_km=round(d, 2),
               travel_min=round(d / SCOOTER_SPEED_KMH * 60, 1))


# ---------------------------------------------------------------------------
# The two topologies
# ---------------------------------------------------------------------------
def build_radial() -> nx.Graph:
    """Hub-and-spoke: every zone connects only to the hub (Trindade)."""
    G = build_nodes(nx.Graph(name="radial"))
    for zone in G.nodes:
        if zone != HUB:
            add_link(G, HUB, zone)
    return G


def build_small_world(k: int = SMALL_WORLD_K, p: float = SMALL_WORLD_P,
                      seed: int = SEED) -> nx.Graph:
    """
    Geographic small-world mesh (same idea as Watts-Strogatz, but on a map):
      1. each zone links to its k geographically nearest zones;
      2. each link is rewired with probability p to a random zone,
         unless that would disconnect the city.
    The seed makes the random choices identical on every run.
    """
    rng = random.Random(seed)
    G = build_nodes(nx.Graph(name="small_world"))
    zones = list(G.nodes)

    # Step 1: k nearest neighbours
    for u in zones:
        others = sorted(
            (z for z in zones if z != u),
            key=lambda z: haversine_km(G.nodes[u]["lat"], G.nodes[u]["lon"],
                                       G.nodes[z]["lat"], G.nodes[z]["lon"]),
        )
        for v in others[:k]:
            add_link(G, u, v)

    # Step 2: random rewiring (shortcuts across the city)
    for u, v in sorted(G.edges):
        if rng.random() < p:
            candidates = [z for z in zones if z != u and not G.has_edge(u, z)]
            if not candidates:
                continue
            w = rng.choice(candidates)
            G.remove_edge(u, v)
            add_link(G, u, w)
            if not nx.is_connected(G):          # undo if the city splits
                G.remove_edge(u, w)
                add_link(G, u, v)

    return G


def build_networks() -> dict[str, nx.Graph]:
    """Both topologies, checked: same 10 nodes, every zone reachable."""
    networks = {"radial": build_radial(), "small_world": build_small_world()}
    for name, G in networks.items():
        assert G.number_of_nodes() == len(ZONES), f"{name}: wrong number of zones"
        assert nx.is_connected(G), f"{name}: some zones are unreachable"
    return networks


# ---------------------------------------------------------------------------
# SNA metrics (Phase 2.3)
# ---------------------------------------------------------------------------
def network_metrics(G: nx.Graph) -> tuple[pd.DataFrame, dict]:
    """
    Returns two things:
      * zone_df : one row per zone (who is central in this network?)
      * summary : one dict for the whole network (how is the city connected?)
    Distances use travel time (minutes), so a 30-minute link counts as "far".
    """
    betweenness = nx.betweenness_centrality(G, weight="travel_min", normalized=True)
    closeness = nx.closeness_centrality(G, distance="travel_min")
    minutes = dict(nx.all_pairs_dijkstra_path_length(G, weight="travel_min"))
    clustering = nx.clustering(G)

    rows = []
    for zone, attrs in G.nodes(data=True):
        others = [m for z, m in minutes[zone].items() if z != zone]
        rows.append({
            "zone": zone,
            "zone_type": attrs["zone_type"],
            "demand_a": attrs["demand_a"],
            "priority": attrs["priority"],
            "degree": G.degree(zone),                                  # number of direct links
            "betweenness": round(betweenness[zone], 3),                # share of shortest paths through it
            "closeness": round(closeness[zone], 4),                    # 1 / average minutes to others
            "avg_min_to_others": round(sum(others) / len(others), 1),  # same idea, easier to read
            "clustering": round(clustering[zone], 3),                  # are its neighbours linked to each other?
        })
    zone_df = pd.DataFrame(rows).sort_values("betweenness", ascending=False)

    summary = {
        "network": G.graph["name"],
        "zones": G.number_of_nodes(),
        "links": G.number_of_edges(),
        "density": round(nx.density(G), 3),                            # links / possible links
        "diameter_links": nx.diameter(G),                              # longest shortest path, in hops
        "diameter_min": round(max(max(d.values()) for d in minutes.values()), 1),  # same, in minutes
        "avg_path_links": round(nx.average_shortest_path_length(G), 2),
        "avg_path_min": round(nx.average_shortest_path_length(G, weight="travel_min"), 1),
        "avg_clustering": round(nx.average_clustering(G), 3),
        "max_betweenness_zone": zone_df.iloc[0]["zone"],
    }
    return zone_df, summary


def save_metrics(networks: dict[str, nx.Graph], out_dir: str = "outputs") -> pd.DataFrame:
    """Write zone_metrics_<network>.csv for each network and network_metrics.csv."""
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    summaries = []
    for name, G in networks.items():
        zone_df, summary = network_metrics(G)
        zone_df.to_csv(out / f"zone_metrics_{name}.csv", index=False)
        summaries.append(summary)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out / "network_metrics.csv", index=False)
    return summary_df


# ---------------------------------------------------------------------------
# Run directly: build, check, measure, save
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pd.set_option("display.width", 140)
    networks = build_networks()
    for name, G in networks.items():
        zone_df, _ = network_metrics(G)
        print(f"\n=== {name}: {G.number_of_nodes()} zones, {G.number_of_edges()} links ===")
        print(zone_df.to_string(index=False))
    print("\n=== Whole-network comparison ===")
    print(save_metrics(networks).set_index("network").T.to_string())
    print("\nSaved: outputs/zone_metrics_radial.csv, outputs/zone_metrics_small_world.csv, outputs/network_metrics.csv")