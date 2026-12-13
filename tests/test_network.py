"""Phase 2 - the city network."""
import networkx as nx
import pytest

from velogrid.config import HUB, ZONES
from velogrid.network import build_networks, build_radial, build_small_world, haversine_km, network_metrics


def test_haversine_trindade_campanha_is_about_2km():
    (_, _, _, la1, lo1), (_, _, _, la2, lo2) = ZONES["Trindade"], ZONES["Campanha"]
    assert 1.5 < haversine_km(la1, lo1, la2, lo2) < 2.5


@pytest.mark.parametrize("builder", [build_radial, build_small_world])
def test_networks_have_10_heterogeneous_hubs_and_are_connected(builder):
    G = builder()
    assert G.number_of_nodes() == 10 >= 8
    assert nx.is_connected(G)
    types = {d["zone_type"] for _, d in G.nodes(data=True)}
    assert types == {"central", "intermediate", "peripheral"}
    assert all(d["travel_min"] > 0 for _, _, d in G.edges(data=True))


def test_radial_is_a_star_around_trindade():
    G = build_radial()
    assert G.number_of_edges() == 9
    assert G.degree(HUB) == 9
    zone_df, summary = network_metrics(G)
    assert zone_df.set_index("zone").loc[HUB, "betweenness"] == pytest.approx(1.0)
    assert summary["avg_clustering"] == 0


def test_small_world_is_denser_and_has_shorter_paths():
    nets = build_networks()
    _, rad = network_metrics(nets["radial"])
    _, sw = network_metrics(nets["small_world"])
    assert nets["small_world"].number_of_edges() == 22
    assert sw["density"] > rad["density"]
    assert sw["avg_path_min"] < rad["avg_path_min"]
    assert sw["avg_clustering"] > 0


def test_small_world_is_reproducible():
    a, b = build_small_world(), build_small_world()
    assert sorted(a.edges()) == sorted(b.edges())