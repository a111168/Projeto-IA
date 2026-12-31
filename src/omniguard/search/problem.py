"""Route finding formulated as a search problem.

State: the node occupied by the agent. Initial state: `start`.
Goal test: the node belongs to `goals`. Operators: move along an open edge to
an open neighbour. Path cost: sum of the current edge costs, plus any extra
penalty given by the agent (penalties must be >= 0).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import math

from ..environment import BuildingGraph


class SearchProblem:
    def __init__(
        self,
        graph: BuildingGraph,
        start: str,
        goals: Iterable[str],
        penalty: Callable[[str], float] | None = None,
    ) -> None:
        self.graph, self.start, self.penalty = graph, start, penalty
        self.goals = frozenset(goals)

    def successors(self, node: str) -> list[tuple[str, float]]:
        moves = self.graph.neighbors(node)
        if self.penalty is None:
            return moves
        return [(nbr, cost + self.penalty(nbr)) for nbr, cost in moves]

    def path_cost(self, path: list[str]) -> float:
        return sum(dict(self.successors(a))[b] for a, b in zip(path, path[1:]))


@dataclass
class SearchResult:
    """What every algorithm returns; without a path, the default values."""

    path: list[str] | None = None
    cost: float = math.inf
    expanded: int = 0

    @property
    def found(self) -> bool:
        return self.path is not None

    @property
    def next_node(self) -> str | None:
        """First move of the path; None without a path or already at the goal."""
        return self.path[1] if self.path and len(self.path) > 1 else None


def rebuild(parent: dict[str, str | None], node: str) -> list[str]:
    """Follow the parents from the goal back to the start."""
    path = [node]
    while (prev := parent[path[-1]]) is not None:
        path.append(prev)
    return path[::-1]
