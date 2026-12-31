"""The building as a weighted graph that changes over time."""

from __future__ import annotations

from collections.abc import Iterable
import copy

from .models import Edge, Node, NodeType


class BuildingGraph:
    """Nodes are locations; edges are two-way corridors with a cost."""

    def __init__(self, name: str = "OmniGuard Complex") -> None:
        self.name = name
        self._nodes: dict[str, Node] = {}
        self._edges: list[Edge] = []
        self._adj: dict[str, dict[str, Edge]] = {}  # node -> neighbour -> corridor

    def add_node(self, node: Node) -> None:
        self._nodes[node.id] = node
        self._adj[node.id] = {}

    def add_edge(self, u: str, v: str, base_cost: float = 1.0, risk_level: float = 0.0) -> None:
        """Connect two nodes. The heuristics rely on no corridor being cheaper than its length."""
        if base_cost < self.manhattan_distance(u, v):
            raise ValueError(f"{u} - {v}: the cost cannot be lower than the distance")
        edge = Edge(u, v, base_cost, risk_level)
        self._edges.append(edge)
        self._adj[u][v] = self._adj[v][u] = edge

    def clone(self) -> BuildingGraph:
        return copy.deepcopy(self)

    # -- queries --------------------------------------------------------

    def get_node(self, node_id: str) -> Node:
        return self._nodes[node_id]

    def get_edge(self, u: str, v: str) -> Edge:
        return self._adj[u][v]

    def all_nodes(self) -> list[Node]:
        return list(self._nodes.values())

    def all_edges(self) -> list[Edge]:
        return list(self._edges)

    def edges_from(self, node_id: str) -> dict[str, Edge]:
        """Every corridor of a node by neighbour, open or not."""
        return self._adj[node_id]

    def neighbors(self, node_id: str) -> list[tuple[str, float]]:
        """Open neighbours and the current cost of moving there."""
        if self._nodes[node_id].is_blocked:
            return []
        return [
            (nbr, edge.effective_cost)
            for nbr, edge in self._adj[node_id].items()
            if not edge.is_blocked and not self._nodes[nbr].is_blocked
        ]

    def manhattan_distance(self, u: str, v: str) -> float:
        (x1, y1), (x2, y2) = self._nodes[u].pos, self._nodes[v].pos
        return abs(x2 - x1) + abs(y2 - y1)

    def nodes_of_type(self, node_type: NodeType) -> list[Node]:
        return [n for n in self._nodes.values() if n.node_type == node_type]

    def exits(self) -> list[Node]:
        return self.nodes_of_type(NodeType.EXIT)

    def doors(self) -> list[Node]:
        return self.nodes_of_type(NodeType.DOOR)

    def barriers(self) -> list[Node]:
        return self.nodes_of_type(NodeType.BARRIER)

    def drone_bases(self) -> list[Node]:
        return self.nodes_of_type(NodeType.DRONE_BASE)

    def assets(self, only_uncollected: bool = False) -> list[Node]:
        nodes = self.nodes_of_type(NodeType.ASSET)
        return [n for n in nodes if n.has_uncollected_asset] if only_uncollected else nodes

    def charging_stations(self, only_available: bool = False) -> list[Node]:
        nodes = self.nodes_of_type(NodeType.CHARGING_STATION)
        return [n for n in nodes if n.can_recharge] if only_available else nodes

    def evacuation_ok(self, occupied: Iterable[str] = ()) -> bool:
        """Whether every open node and every occupied one can still reach an exit."""
        reached = {n.id for n in self.exits()}
        pending = list(reached)
        while pending:
            for nbr, _ in self.neighbors(pending.pop()):
                if nbr not in reached:
                    reached.add(nbr)
                    pending.append(nbr)
        all_open = {n.id for n in self._nodes.values() if not n.is_blocked}
        return reached >= all_open and reached.issuperset(occupied)
