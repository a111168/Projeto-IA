"""Intruder profiles and decision rules."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..environment import Asset
from ..search import SearchProblem, astar, manhattan
from .base import Agent


@dataclass(frozen=True)
class IntruderProfile:
    speed: float
    quota: int  # number of assets after which it flees
    danger_weight: float  # extra cost for passing near drones
    awareness: float  # radius within which it notices drones


PROFILES = {
    # Greedy and fast: wants more assets and ignores drones.
    "opportunist": IntruderProfile(1.3, quota=3, danger_weight=0.0, awareness=0.0),
    # Cautious and slower: takes one asset and routes around drones.
    "evasive": IntruderProfile(1.1, quota=1, danger_weight=4.0, awareness=4.0),
}


@dataclass
class Intruder(Agent):
    profile: IntruderProfile = PROFILES["opportunist"]
    entered: int = 0  # tick
    loot: list[Asset] = field(default_factory=list)
    status: str = "active"  # active | captured | escaped

    @property
    def speed(self) -> float:
        return self.profile.speed / (1.0 + 0.05 * sum(asset.weight for asset in self.loot))

    def fleeing(self, graph) -> bool:
        """Once the quota is met, or nothing is left to steal, it only wants to leave."""
        return len(self.loot) >= self.profile.quota or not graph.assets(only_uncollected=True)

    def next_step(self, graph, drones) -> str | None:
        """Neighbour to move to, replanning from scratch: best asset or nearest exit."""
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

        options = []  # (value for its cost, route) of each asset within reach
        if not self.fleeing(graph):
            for node in graph.assets(only_uncollected=True):
                result = route([node.id])
                if result.found:
                    options.append((node.asset.value / (1.0 + result.cost), result))
        if options:
            _, best = max(options, key=lambda option: option[0])
        else:
            best = route([n.id for n in graph.exits()])
        return best.next_node
