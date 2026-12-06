"""
Phase 2.1 - The city transit network (NetworkX).

Two graphs with the SAME 10 zones (nodes) and DIFFERENT links (edges):
  * radial      : hub-and-spoke, every zone linked only to Trindade (sparse)
  * small_world : each zone linked to its k nearest zones, then a few links
                  rewired at random (dense, with shortcuts)

Every edge carries two weights:
  * distance_km : straight-line distance between the zones (haversine formula)
  * travel_min  : time to ride that distance on a scooter

Run from the project root:  uv run python -m velogrid.network
"""
import math
import random

import networkx as nx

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
# Quick check when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for name, G in build_networks().items():
        print(f"\n=== {name}: {G.number_of_nodes()} zones, {G.number_of_edges()} links ===")
        for u, v, data in sorted(G.edges(data=True)):
            print(f"  {u:11} - {v:11} {data['distance_km']:5.2f} km  {data['travel_min']:5.1f} min")