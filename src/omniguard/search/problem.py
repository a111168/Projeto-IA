"""Route finding formulated as a search problem.

State: the node occupied by the agent. Initial state: `start`.
Goal test: the node belongs to `goals`. Operators: move along an open edge to
an open neighbour. Path cost: sum of the current edge costs, plus any extra
penalty given by the agent (penalties must be >= 0).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ..environment import BuildingGraph


@dataclass
class SearchProblem:
    graph: BuildingGraph
    start: str
    goals: frozenset[str]
    penalty: Callable[[str], float] | None = None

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
        return [(n, c + self.penalty(n)) for n, c in moves]


@dataclass
class SearchResult:
    path: list[str] | None
    cost: float
    expanded: int

    @property
    def found(self) -> bool:
        return self.path is not None


def rebuild(parent: dict[str, str | None], node: str) -> list[str]:
    path = [node]
    while (prev := parent[path[-1]]) is not None:
        path.append(prev)
    return path[::-1]
