"""Heuristics: heuristic(graph, goals) returns a function node -> estimated cost.

All three are admissible (never above the real cost) and consistent, because a
corridor never costs less than its length and congestion only raises costs.
"""

import heapq
import math


def manhattan(graph, goals):
    """Reference heuristic: distance to the nearest goal as if there were no walls."""
    return lambda node: min(graph.manhattan_distance(node, goal) for goal in goals)


def one_step_lookahead(graph, goals):
    """Own heuristic: real cost of the best next move plus Manhattan from there.

    Never below Manhattan, and it sees the congestion and blocks around the node.
    """
    distance = manhattan(graph, goals)

    def estimate(node):
        if node in goals:
            return 0.0
        moves = graph.neighbors(node)
        return min((cost + distance(nbr) for nbr, cost in moves), default=math.inf)

    return estimate


class StaticDistanceHeuristic:
    """Own heuristic: exact distance in the building with everything open.

    Walls count; doors, barriers, blocks and congestion are ignored. The table
    of each set of goals is computed once, so use one instance per building.
    """

    def __init__(self):
        self._tables = {}

    def __call__(self, graph, goals):
        if goals not in self._tables:
            self._tables[goals] = self._distances(graph, goals)
        table = self._tables[goals]
        return lambda node: table.get(node, math.inf)

    @staticmethod
    def _distances(graph, goals):
        """Dijkstra from all the goals at once."""
        dist = {goal: 0.0 for goal in goals}
        queue = [(0.0, goal) for goal in goals]
        while queue:
            d, node = heapq.heappop(queue)
            if d > dist[node]:
                continue
            for nbr, edge in graph.edges_from(node).items():
                new = d + edge.base_cost
                if new < dist.get(nbr, math.inf):
                    dist[nbr] = new
                    heapq.heappush(queue, (new, nbr))
        return dist
