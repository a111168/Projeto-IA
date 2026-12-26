"""Heuristic factories: factory(graph, goals) -> (node -> estimated cost).

Current edge costs are base_cost * multiplier; blocked edges and closed nodes
are removed. A heuristic h is admissible if h(n) <= h*(n), and consistent if
h(n) <= c(n, m) + h(m). Both claims below hold for the graph as it is when the
search runs (every search replans from scratch).
"""

from __future__ import annotations

import heapq
import math


def zero(graph, goals):
    return lambda node: 0.0


def manhattan(graph, goals):
    """Reference heuristic: Manhattan distance times the cheapest unit cost.

    Admissible and consistent.
    """
    scale = min(
        (e.effective_cost / d for e in graph.all_edges()
         if not e.is_blocked and (d := graph.manhattan_distance(e.source, e.target)) > 0),
        default=0.0,
    )
    return lambda node: scale * min(graph.manhattan_distance(node, g) for g in goals)


class OneStepLookaheadHeuristic:
    """Own heuristic 2: real cost of the next move plus Manhattan from there.

    h(n) = min over open neighbours m of c(n, m) + manhattan(m); 0 at a goal.
    Admissible: every path from n starts with one of those moves. Consistent:
    h(n) <= c(n, m) + manhattan(m) <= c(n, m) + h(m). Never below Manhattan,
    and it sees congestion and blocks around n.
    """

    def __call__(self, graph, goals):
        base = manhattan(graph, goals)
        return lambda node: 0.0 if node in goals else min(
            (cost + base(nbr) for nbr, cost in graph.neighbors(node)), default=math.inf
        )


class StaticDistanceHeuristic:
    """Own heuristic 1: exact distance in the building without obstacles.

    Relaxed problem: walls are kept, but doors, barriers, blocks and congestion
    are ignored. Dynamics can only remove edges or raise costs, so it stays
    admissible and consistent (scaled down if a multiplier below 1 is set).
    Tables are cached per goal set: use one instance per building.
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
