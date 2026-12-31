"""Movement shared by drones and intruders.

An agent is on `node`, or on its way from there to `next_node`. The cost of a
corridor is fixed on departure: a block or congestion that appears later does
not affect an agent already inside it.

Agents stop at every node until the next move, so that captures can always be
checked there. What was left of the move is added to the next one.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class Agent:
    id: str
    node: str
    next_node: str | None = None
    progress: float = 0.0  # fraction of the corridor already covered
    edge_cost: float = 0.0
    leftover: float = 0.0  # movement not used when it reached the node

    def occupied(self) -> list[str]:
        """Nodes the building must not close."""
        return [self.node] if self.next_node is None else [self.node, self.next_node]

    def depart(self, graph, next_node: str) -> None:
        self.next_node, self.progress = next_node, 0.0
        self.edge_cost = graph.get_edge(self.node, next_node).effective_cost

    def advance(self, budget: float) -> float:
        """Move up to `budget` cost units along the corridor; return the distance used."""
        used = min(budget, (1.0 - self.progress) * self.edge_cost)
        self.progress += used / self.edge_cost
        if self.progress >= 1.0 - 1e-9:
            self.node, self.next_node, self.progress = self.next_node, None, 0.0
            self.leftover = budget - used
        return used

    def position_in(self, u: str, v: str) -> float | None:
        """Fraction of the corridor u -> v where the agent is; None if it is elsewhere."""
        if self.next_node is None:
            return {u: 0.0, v: 1.0}.get(self.node)
        places = {(u, v): self.progress, (v, u): 1.0 - self.progress}
        return places.get((self.node, self.next_node))


def gap(a: Agent, b: Agent) -> float:
    """Separation in fractions of a corridor; inf if they do not share a node or corridor."""
    if a.next_node is None and b.next_node is None:
        return 0.0 if a.node == b.node else math.inf
    moving = a if a.next_node is not None else b
    x, y = (agent.position_in(moving.node, moving.next_node) for agent in (a, b))
    return math.inf if x is None or y is None else abs(x - y)
