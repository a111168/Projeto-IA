"""Heuristic factories: factory(graph, goals) -> (node -> estimated cost)."""

from __future__ import annotations

import heapq
import math


def zero(graph, goals):
    return lambda node: 0.0


def _unit_costs(graph) -> list[float]:
    """Current cost per unit of Manhattan distance, for every open edge."""
    return [
        e.effective_cost / d
        for e in graph.all_edges()
        if not e.is_blocked and (d := graph.manhattan_distance(e.source, e.target)) > 0
    ]


def _scaled_manhattan(graph, goals, scale: float):
    return lambda node: scale * min(graph.manhattan_distance(node, g) for g in goals)


def manhattan(graph, goals):
    """Reference heuristic. Admissible: scaled by the cheapest unit cost."""
    return _scaled_manhattan(graph, goals, min(_unit_costs(graph), default=0.0))


class CongestionScaledHeuristic:
    """Own heuristic 1: Manhattan scaled by the MEAN current unit cost.

    Reacts to congestion. NOT admissible: it may return costlier paths in
    exchange for fewer expansions.
    """

    def __call__(self, graph, goals):
        costs = _unit_costs(graph)
        scale = sum(costs) / len(costs) if costs else 0.0
        return _scaled_manhattan(graph, goals, scale)


class StaticDistanceHeuristic:
    """Own heuristic 2: exact distance on the building ignoring obstacles.

    Uses base costs (walls respected; doors, barriers and blocks ignored),
    scaled by the smallest current multiplier. Admissible and consistent.
    Tables are cached per goal set, so use one instance per building.
    """

    def __init__(self) -> None:
        self._cache: dict[frozenset[str], dict[str, float]] = {}

    def __call__(self, graph, goals):
        table = self._cache.get(goals)
        if table is None:
            table = self._cache[goals] = self._distances(graph, goals)
        scale = min([1.0] + [e.cost_multiplier for e in graph.all_edges()])
        return lambda node: scale * table.get(node, math.inf)

    @staticmethod
    def _distances(graph, goals) -> dict[str, float]:
        """Multi-source Dijkstra; assumes bidirectional edges."""
        dist = {g: 0.0 for g in goals}
        queue = [(0.0, g) for g in goals]
        heapq.heapify(queue)
        while queue:
            d, node = heapq.heappop(queue)
            if d > dist[node]:
                continue
            for nbr, _ in graph.neighbors(node, include_blocked=True):
                new = d + graph.get_edge(nbr, node).base_cost
                if new < dist.get(nbr, math.inf):
                    dist[nbr] = new
                    heapq.heappush(queue, (new, nbr))
        return dist
