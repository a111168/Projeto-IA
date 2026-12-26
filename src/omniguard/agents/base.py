"""Movement shared by all agents.

An agent is either on `node` or moving along the edge node -> next_node. The
edge cost is fixed on departure: a block or congestion that appears later does
not affect an agent already inside that corridor.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Agent:
    id: str
    node: str
    next_node: str | None = None
    progress: float = 0.0  # fraction of the current edge already covered
    edge_cost: float = 0.0

    def occupied(self) -> list[str]:
        """Nodes the environment must not close."""
        return [self.node] if self.next_node is None else [self.node, self.next_node]

    def depart(self, graph, next_node: str) -> None:
        edge = graph.get_edge(self.node, next_node)
        self.next_node, self.edge_cost, self.progress = next_node, edge.effective_cost, 0.0

    def advance(self, budget: float) -> float:
        """Move up to `budget` cost units along the edge; return the distance used."""
        if self.next_node is None:
            return 0.0
        used = min(budget, (1.0 - self.progress) * self.edge_cost)
        self.progress += used / self.edge_cost
        if self.progress >= 1.0 - 1e-9:
            self.node, self.next_node, self.progress = self.next_node, None, 0.0
        return used


def gap(a: Agent, b: Agent) -> float:
    """Separation in fractions of an edge; inf if not on a common node or edge."""

    def at(agent: Agent, u: str, v: str) -> float | None:
        if agent.next_node is None:
            return 0.0 if agent.node == u else 1.0 if agent.node == v else None
        if (agent.node, agent.next_node) == (u, v):
            return agent.progress
        if (agent.node, agent.next_node) == (v, u):
            return 1.0 - agent.progress
        return None

    moving = a if a.next_node is not None else b
    if moving.next_node is None:
        return 0.0 if a.node == b.node else float("inf")
    x, y = at(a, moving.node, moving.next_node), at(b, moving.node, moving.next_node)
    return float("inf") if x is None or y is None else abs(x - y)
