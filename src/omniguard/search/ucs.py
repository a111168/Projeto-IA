"""Uniform-cost search (uninformed)."""

from .astar import astar
from .problem import SearchProblem, SearchResult


def ucs(problem: SearchProblem) -> SearchResult:
    """Expand the cheapest node first: optimal. It is A* with a heuristic of zero."""
    return astar(problem, lambda graph, goals: lambda node: 0.0)
