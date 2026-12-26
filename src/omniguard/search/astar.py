"""A* search."""

from __future__ import annotations

import heapq
import math

from .problem import SearchProblem, SearchResult, rebuild


def astar(problem: SearchProblem, heuristic) -> SearchResult:
    """`heuristic` is a factory: heuristic(graph, goals) -> (node -> estimate)."""
    if not problem.goals:
        return SearchResult(None, math.inf, 0)
    h = heuristic(problem.graph, problem.goals)
    parent: dict[str, str | None] = {problem.start: None}
    cost = {problem.start: 0.0}
    frontier = [(h(problem.start), 0.0, problem.start)]
    expanded = 0
    while frontier:
        _, g, node = heapq.heappop(frontier)
        if g > cost[node]:
            continue  # outdated entry
        if node in problem.goals:
            return SearchResult(rebuild(parent, node), g, expanded)
        expanded += 1
        for nbr, step in problem.successors(node):
            new_cost = g + step
            if new_cost < cost.get(nbr, math.inf):
                cost[nbr] = new_cost
                parent[nbr] = node
                heapq.heappush(frontier, (new_cost + h(nbr), new_cost, nbr))
    return SearchResult(None, math.inf, expanded)
