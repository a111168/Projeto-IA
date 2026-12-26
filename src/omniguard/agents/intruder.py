"""Intruder profiles and decision rules."""

from __future__ import annotations

from dataclasses import dataclass

from ..search import SearchProblem, astar, manhattan, uniform_cost
from .base import Agent


@dataclass(frozen=True)
class IntruderProfile:
    name: str
    speed: float
    quota: int  # number of assets after which it flees
    danger_weight: float  # extra cost for passing near drones
    awareness: float  # radius within which it notices drones


PROFILES = {
    # Greedy and fast: wants more assets and ignores drones.
    "opportunist": IntruderProfile("opportunist", 1.3, 3, 0.0, 0.0),
    # Cautious and slower: takes one asset and routes around drones.
    "evasive": IntruderProfile("evasive", 1.1, 1, 4.0, 4.0),
}


@dataclass
class Intruder(Agent):
    profile: IntruderProfile = PROFILES["opportunist"]
    loot_count: int = 0
    loot_value: float = 0.0
    loot_weight: float = 0.0
    status: str = "active"  # active | captured | escaped

    @property
    def speed(self) -> float:
        return self.profile.speed / (1.0 + 0.05 * self.loot_weight)

    def next_step(self, graph, drones) -> tuple[str | None, int]:
        """Return (neighbour to move to, nodes expanded), replanning from scratch."""
        near = [
            d.node for d in drones
            if graph.manhattan_distance(self.node, d.node) <= self.profile.awareness
        ]

        def danger(node: str) -> float:
            return sum(
                self.profile.danger_weight / (1.0 + graph.manhattan_distance(node, d))
                for d in near
            )

        def route(goals):
            return astar(SearchProblem(graph, self.node, goals, danger), manhattan)

        exits = [n.id for n in graph.exits()]
        assets = graph.assets(only_uncollected=True)
        fleeing = self.loot_count >= self.profile.quota or not assets
        expanded = 0
        if not fleeing:
            # Best value per cost among all assets.
            best, best_score = None, 0.0
            for node in assets:
                result = route([node.id])
                expanded += result.expanded
                if result.found:
                    score = node.asset.value / (1.0 + result.cost)
                    if score > best_score:
                        best, best_score = result, score
            if best and len(best.path) > 1:
                return best.path[1], expanded
        result = route(exits)
        expanded += result.expanded
        path = result.path
        return (path[1] if path and len(path) > 1 else None), expanded
