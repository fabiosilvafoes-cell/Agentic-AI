"""
Phase 2.4 - Figures of the two transit networks (for the report and slides).

Each zone is drawn at its real position (longitude = x, latitude = y), so the
picture reads like a map of Porto.
  * node size   = demand of the zone (a_v)
  * node colour = orange for equity-priority zones, blue for the others
  * line width  = thicker for shorter (faster) links

Run from the project root:  uv run python -m velogrid.plot_network
Output: outputs/figures/network_radial.png
        outputs/figures/network_small_world.png
        outputs/figures/network_comparison.png  (both side by side)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx

from velogrid.network import build_networks, network_metrics

OUT_DIR = Path("outputs/figures")
PRIORITY_COLOUR = "#E8743B"   # orange: equity-priority zones
OTHER_COLOUR = "#4C78A8"      # blue: all other zones
EDGE_COLOUR = "#9A9A9A"
TITLES = {"radial": "Radial (hub-and-spoke)", "small_world": "Small-world (mesh)"}

# Label offsets in points, so names in the crowded city centre do not overlap
LABEL_OFFSET = {
    "Trindade": (-6, 15), "Aliados": (-14, -15), "Bonfim": (12, -14),
    "Campanha": (30, -2), "Boavista": (-22, 12), "Asprela": (16, 12),
    "Matosinhos": (0, 14), "Maia": (0, 14), "Aldoar": (0, -16), "Rio Tinto": (0, 14),
}


def draw_network(G: nx.Graph, ax: plt.Axes) -> None:
    """Draw one network on a matplotlib axis."""
    pos = {z: (d["lon"], d["lat"]) for z, d in G.nodes(data=True)}

    # Links: width inversely proportional to travel time
    for u, v, d in G.edges(data=True):
        width = max(0.6, 12 / d["travel_min"])
        (x1, y1), (x2, y2) = pos[u], pos[v]
        ax.plot([x1, x2], [y1, y2], color=EDGE_COLOUR, linewidth=width, zorder=1)

    # Zones: size from demand, colour from priority
    for z, d in G.nodes(data=True):
        colour = PRIORITY_COLOUR if d["priority"] else OTHER_COLOUR
        size = (d["demand_a"] - 80) * 4          # 105 -> 100, 175 -> 380
        ax.scatter(*pos[z], s=size, color=colour, edgecolor="white",
                   linewidth=1.2, zorder=2)
        ax.annotate(z, pos[z], xytext=LABEL_OFFSET.get(z, (0, 12)),
                    textcoords="offset points", ha="center", va="center",
                    fontsize=8.5, zorder=3,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    # Title with the key numbers from Phase 2.3
    _, s = network_metrics(G)
    ax.set_title(f"{TITLES[G.graph['name']]}\n"
                 f"{s['links']} links · density {s['density']} · "
                 f"avg trip {s['avg_path_min']} min · worst trip {s['diameter_min']} min",
                 fontsize=10)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1 / 0.75)   # roughly correct shape at Porto's latitude
    ax.margins(0.12)
    ax.grid(alpha=0.2)


def legend_handles() -> list:
    return [
        Line2D([], [], marker="o", linestyle="", color=PRIORITY_COLOUR, markersize=8,
               label="Equity-priority zone"),
        Line2D([], [], marker="o", linestyle="", color=OTHER_COLOUR, markersize=8,
               label="Other zone"),
        Line2D([], [], color=EDGE_COLOUR, linewidth=2.5, label="Link (thicker = faster)"),
    ]


def save_figures() -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    networks = build_networks()
    saved = []

    # One figure per network
    for name, G in networks.items():
        fig, ax = plt.subplots(figsize=(7, 6.5))
        draw_network(G, ax)
        ax.legend(handles=legend_handles(), loc="lower left", fontsize=8,
                  title="Node size = demand", title_fontsize=8)
        path = OUT_DIR / f"network_{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        saved.append(path)

    # Both side by side (for the presentation)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    for ax, G in zip(axes, networks.values()):
        draw_network(G, ax)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 0.0),
               title="Node size = demand", title_fontsize=9)
    fig.suptitle("Same 10 zones, two ways of connecting them", fontsize=13)
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    path = OUT_DIR / "network_comparison.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    saved.append(path)
    return saved


if __name__ == "__main__":
    for p in save_figures():
        print(f"Saved {p}")