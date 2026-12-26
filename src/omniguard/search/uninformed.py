"""Uninformed search: breadth-first and uniform-cost."""

from __future__ import annotations

from collections import deque
import math

from .astar import astar
from .heuristics import zero
from .problem import SearchProblem, SearchResult, rebuild


def breadth_first(problem: SearchProblem) -> SearchResult:
    """Fewest moves; ignores edge costs when choosing the path."""
    parent: dict[str, str | None] = {problem.start: None}
    cost = {problem.start: 0.0}
    queue = deque([problem.start])
    expanded = 0
    while queue:
        node = queue.popleft()
        if node in problem.goals:
            return SearchResult(rebuild(parent, node), cost[node], expanded)
        expanded += 1
        for nbr, step in problem.successors(node):
            if nbr not in parent:
                parent[nbr] = node
                cost[nbr] = cost[node] + step
                queue.append(nbr)
    return SearchResult(None, math.inf, expanded)


def uniform_cost(problem: SearchProblem) -> SearchResult:
    """Cheapest path (A* with a null heuristic)."""
    return astar(problem, zero)
