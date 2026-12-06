"""
Phase 4.1 - Commuter agents (Mesa) and their friendship network.

Each commuter lives in one zone and, every round:
  1. EXPERIENCE: tries to ride with their current operator. The ride is BAD if the
     wait is longer than MAX_WAIT_MIN or the price is above what they accept.
  2. DECIDE (word of mouth): looks at what happened to their friends.
       * riding, and (own ride was bad OR too many friends complain about my operator)
           -> switch to the other operator, if it exists in my zone and friends are
              not complaining about it too; otherwise give up (operator = None)
       * not riding, and at least half of my riding friends are happy
           -> come back, choosing the operator my friends complain about least
Both steps run for ALL commuters before anyone changes, so the order in which
agents act does not matter (decisions use a snapshot of this round).
"""
import networkx as nx
from mesa import Agent

from velogrid.config import (MAX_WAIT_MIN, REJOIN_SHARE, SEED, SOCIAL_K, SOCIAL_P,
                             WAIT_NOISE)

VELOGRID, METROMOVE = "VeloGrid", "MetroMove"
OPERATORS = (VELOGRID, METROMOVE)

# Zones in a geographic loop around the city, so that commuters next to each other
# on the Watts-Strogatz ring live in the same or a neighbouring zone.
ZONE_RING = ["Matosinhos", "Aldoar", "Boavista", "Aliados", "Trindade", "Bonfim",
             "Campanha", "Rio Tinto", "Asprela", "Maia"]


def other(op: str) -> str:
    return METROMOVE if op == VELOGRID else VELOGRID


class Commuter(Agent):
    """One resident of the city who may ride shared scooters."""

    def __init__(self, model, zone: str, tolerance: float, max_price: float):
        super().__init__(model)
        self.zone = zone
        self.tolerance = tolerance          # share of complaining friends tolerated
        self.max_price = max_price          # highest monthly price accepted (EUR)
        self.operator: str | None = None    # VeloGrid, MetroMove or None (not riding)
        self.friends: list["Commuter"] = []
        # what happened this round (read by friends in the decide step)
        self.rode_with: str | None = None
        self.bad = False
        self.wait: float | None = None
        self.price_paid: float | None = None
        self.last_action = "none"           # stay / switch / drop / rejoin / none

    # ---- step 1 -----------------------------------------------------------
    def experience(self) -> None:
        self.rode_with = self.operator
        if self.operator is None:
            self.bad, self.wait, self.price_paid = False, None, None
            return
        wait, price = self.model.service(self.zone, self.operator)
        self.wait = wait * self.random.lognormvariate(0, WAIT_NOISE)
        self.price_paid = price
        self.bad = self.wait > MAX_WAIT_MIN or price > self.max_price

    # ---- word of mouth ------------------------------------------------------
    def complaints(self, op: str) -> float:
        """Share of my friends who rode with `op` this round and had a bad ride."""
        if not self.friends:
            return 0.0
        return sum(f.rode_with == op and f.bad for f in self.friends) / len(self.friends)

    def happy_riding_friends(self) -> float:
        riders = [f for f in self.friends if f.rode_with is not None]
        return sum(not f.bad for f in riders) / len(riders) if riders else 0.0

    # ---- step 2 -----------------------------------------------------------
    def decide(self) -> None:
        self.last_action = "stay" if self.operator else "none"
        if self.operator is not None:
            own_bad = self.bad
            friends_bad = self.complaints(self.operator) >= self.tolerance
            if own_bad or friends_bad:
                alt = other(self.operator)
                alt_ok = (self.model.fleet(self.zone, alt) > 0
                          and self.complaints(alt) < self.tolerance)
                self.operator = alt if alt_ok else None
                self.last_action = "switch" if alt_ok else "drop"
                self.reason = "own" if own_bad else "friends"
        elif self.happy_riding_friends() >= REJOIN_SHARE:
            available = [op for op in OPERATORS if self.model.fleet(self.zone, op) > 0]
            if available:
                self.operator = min(available, key=self.complaints)
                self.last_action = "rejoin"


def build_social_network(commuters: list[Commuter], k: int = SOCIAL_K,
                         p: float = SOCIAL_P, seed: int = SEED) -> nx.Graph:
    """
    Watts-Strogatz small-world friendship network.
    Commuters are placed around the ring zone by zone (ZONE_RING order), so most
    friends live in the same or a neighbouring zone; a share p of friendships is
    rewired to random people anywhere in the city.
    """
    ordered = sorted(commuters, key=lambda c: (ZONE_RING.index(c.zone), c.unique_id))
    G = nx.watts_strogatz_graph(len(ordered), k, p, seed=seed)
    G = nx.relabel_nodes(G, {i: c for i, c in enumerate(ordered)})
    for c in ordered:
        c.friends = list(G.neighbors(c))
    return G