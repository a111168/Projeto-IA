"""Building graph representation and evacuation route invariant checks (Part 1)."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
import copy
import math
from typing import Any

from .models import Asset, Edge, Node, NodeType


class BuildingGraph:
    """Weighted, dynamic graph modeling a high-security smart facility.

    Nodes represent physical locations (corridors, doors, security barriers,
    valuable assets, charging stations, exits, and drone bases). Edges
    represent traversable connections with base and dynamic traversal costs.
    """

    def __init__(self, name: str = "OmniGuard Complex", metadata: dict[str, Any] | None = None) -> None:
        self.name: str = name
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}
        self._nodes: dict[str, Node] = {}
        self._adj: dict[str, dict[str, Edge]] = {}
        self._rev_adj: dict[str, set[str]] = {}
        self.topology_version: int = 0
        self._scales: tuple[float, float] = (0.0, 1.0)
        self._scales_version: int | None = None

    # ------------------------------------------------------------------
    # Basic structure & mutation
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node_id: str) -> bool:
        return node_id in self._nodes

    def add_node(self, node: Node) -> Node:
        """Add a node to the graph."""
        if node.id in self._nodes:
            raise ValueError(f"Node '{node.id}' already exists in the graph")
        self._nodes[node.id] = node
        self._adj[node.id] = {}
        self._rev_adj[node.id] = set()
        self.topology_version += 1
        return node

    def remove_node(self, node_id: str) -> None:
        """Remove a node and all incident edges from the graph."""
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node '{node_id}'")
        for target in list(self._adj[node_id].keys()):
            self._rev_adj[target].discard(node_id)
        for source in list(self._rev_adj[node_id]):
            self._adj[source].pop(node_id, None)
        del self._adj[node_id]
        del self._rev_adj[node_id]
        del self._nodes[node_id]
        self.topology_version += 1

    def add_edge(
        self,
        source: str,
        target: str,
        base_cost: float | None = None,
        cost_multiplier: float = 1.0,
        is_blocked: bool = False,
        risk_level: float = 0.0,
        bidirectional: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> Edge:
        """Add a directed or bidirectional edge between two existing nodes."""
        if source not in self._nodes:
            raise KeyError(f"Unknown source node '{source}'")
        if target not in self._nodes:
            raise KeyError(f"Unknown target node '{target}'")
        if source == target:
            raise ValueError(f"Self-loops are not supported ('{source}')")

        if base_cost is None:
            dist = self.euclidean_distance(source, target)
            base_cost = dist if dist > 0.0 else 1.0

        edge_meta = dict(metadata) if metadata else {}
        edge = Edge(
            source=source,
            target=target,
            base_cost=base_cost,
            cost_multiplier=cost_multiplier,
            is_blocked=is_blocked,
            risk_level=risk_level,
            metadata=edge_meta,
        )
        self._adj[source][target] = edge
        self._rev_adj[target].add(source)

        if bidirectional:
            rev_edge = Edge(
                source=target,
                target=source,
                base_cost=base_cost,
                cost_multiplier=cost_multiplier,
                is_blocked=is_blocked,
                risk_level=risk_level,
                metadata=dict(edge_meta),
            )
            self._adj[target][source] = rev_edge
            self._rev_adj[source].add(target)

        self.topology_version += 1
        return edge

    def get_node(self, node_id: str) -> Node:
        """Return node by ID or raise KeyError."""
        return self._nodes[node_id]

    def has_node(self, node_id: str) -> bool:
        return node_id in self._nodes

    def get_edge(self, source: str, target: str) -> Edge | None:
        """Return edge from source to target if present, else None."""
        return self._adj.get(source, {}).get(target)

    def all_nodes(self) -> list[Node]:
        return list(self._nodes.values())

    def all_edges(self, unique_undirected: bool = False) -> list[Edge]:
        """Return all edges; optionally deduplicate bidirectional pairs."""
        edges: list[Edge] = []
        seen: set[tuple[str, str]] = set()
        for u, nbrs in self._adj.items():
            for v, edge in nbrs.items():
                if unique_undirected:
                    key = (u, v) if u <= v else (v, u)
                    if key in seen:
                        continue
                    seen.add(key)
                edges.append(edge)
        return edges

    # ------------------------------------------------------------------
    # Traversal queries (interface for Part 2 search & Part 3 agents)
    # ------------------------------------------------------------------

    def is_traversable(self, source: str, target: str) -> bool:
        """Check whether an agent can move directly from source to target."""
        if source not in self._nodes or target not in self._nodes:
            return False
        edge = self._adj[source].get(target)
        if edge is None or edge.is_blocked:
            return False
        return self._nodes[source].is_traversable and self._nodes[target].is_traversable

    def neighbors(self, node_id: str, include_blocked: bool = False) -> list[tuple[str, float]]:
        """Return list of (neighbor_id, effective_cost) from node_id.

        By default, omits blocked edges and blocked destination nodes so search
        algorithms only expand valid moves.
        """
        if node_id not in self._nodes:
            raise KeyError(f"Unknown node '{node_id}'")
        if not include_blocked and not self._nodes[node_id].is_traversable:
            return []

        result: list[tuple[str, float]] = []
        for target_id, edge in self._adj[node_id].items():
            target_node = self._nodes[target_id]
            if include_blocked:
                result.append((target_id, edge.effective_cost))
            elif not edge.is_blocked and target_node.is_traversable:
                result.append((target_id, edge.effective_cost))
        return result

    def min_edge_cost(self) -> float:
        """Minimum positive effective cost across all non-blocked edges."""
        costs = [
            e.effective_cost
            for nbrs in self._adj.values()
            for e in nbrs.values()
            if not e.is_blocked
        ]
        return min(costs) if costs else 1.0

    def cost_scales(self) -> tuple[float, float]:
        """Return (cheapest cost per Manhattan unit, lowest multiplier up to 1).

        Used by the heuristics. Recomputed only when the building changes.
        """
        if self._scales_version != self.topology_version:
            edges = self.all_edges()
            per_unit = min(
                (e.effective_cost / d for e in edges
                 if not e.is_blocked and (d := self.manhattan_distance(e.source, e.target)) > 0),
                default=0.0,
            )
            multiplier = min([1.0] + [e.cost_multiplier for e in edges])
            self._scales = (per_unit, multiplier)
            self._scales_version = self.topology_version
        return self._scales

    # ------------------------------------------------------------------
    # Dynamic state mutations
    # ------------------------------------------------------------------

    def set_node_blocked(self, node_id: str, blocked: bool) -> bool:
        """Set blocked status on a node. Returns True if the state changed."""
        node = self._nodes[node_id]
        if node.is_blocked == blocked:
            return False
        node.is_blocked = blocked
        self.topology_version += 1
        return True

    def set_charging_available(self, node_id: str, available: bool) -> bool:
        """Enable or disable a charging station. Returns True if changed."""
        node = self._nodes[node_id]
        if node.node_type != NodeType.CHARGING_STATION:
            raise ValueError(f"Node '{node_id}' is not a charging station")
        if node.is_available == available:
            return False
        node.is_available = available
        self.topology_version += 1
        return True

    def set_edge_blocked(
        self, source: str, target: str, blocked: bool, bidirectional: bool = True
    ) -> bool:
        """Block or unblock an edge (and optionally its reverse)."""
        edge = self.get_edge(source, target)
        if edge is None:
            raise KeyError(f"No edge from '{source}' to '{target}'")
        changed = False
        if edge.is_blocked != blocked:
            edge.is_blocked = blocked
            changed = True
        if bidirectional:
            rev = self.get_edge(target, source)
            if rev is not None and rev.is_blocked != blocked:
                rev.is_blocked = blocked
                changed = True
        if changed:
            self.topology_version += 1
        return changed

    def set_edge_cost_multiplier(
        self, source: str, target: str, multiplier: float, bidirectional: bool = True
    ) -> bool:
        """Update cost multiplier on an edge (e.g., congestion or clearance)."""
        if multiplier <= 0.0:
            raise ValueError(f"multiplier must be positive, got {multiplier}")
        edge = self.get_edge(source, target)
        if edge is None:
            raise KeyError(f"No edge from '{source}' to '{target}'")
        changed = False
        if not math.isclose(edge.cost_multiplier, multiplier):
            edge.cost_multiplier = multiplier
            changed = True
        if bidirectional:
            rev = self.get_edge(target, source)
            if rev is not None and not math.isclose(rev.cost_multiplier, multiplier):
                rev.cost_multiplier = multiplier
                changed = True
        if changed:
            self.topology_version += 1
        return changed

    def collect_asset(self, node_id: str, collector_id: str) -> Asset | None:
        """Mark an asset at node_id as collected by collector_id."""
        node = self._nodes[node_id]
        if not node.has_uncollected_asset or node.asset is None:
            return None
        node.asset.collected = True
        node.asset.collected_by = collector_id
        node.is_available = False
        return node.asset

    # ------------------------------------------------------------------
    # Typed queries & geometry helpers
    # ------------------------------------------------------------------

    def nodes_of_type(self, node_type: NodeType) -> list[Node]:
        return [n for n in self._nodes.values() if n.node_type == node_type]

    def exits(self, only_open: bool = True) -> list[Node]:
        return [
            n
            for n in self._nodes.values()
            if n.node_type == NodeType.EXIT and (not only_open or n.is_traversable)
        ]

    def assets(self, only_uncollected: bool = False) -> list[Node]:
        return [
            n
            for n in self._nodes.values()
            if n.node_type == NodeType.ASSET
            and (not only_uncollected or n.has_uncollected_asset)
        ]

    def charging_stations(self, only_available: bool = False) -> list[Node]:
        return [
            n
            for n in self._nodes.values()
            if n.node_type == NodeType.CHARGING_STATION
            and (not only_available or n.can_recharge)
        ]

    def doors(self) -> list[Node]:
        return self.nodes_of_type(NodeType.DOOR)

    def barriers(self) -> list[Node]:
        return self.nodes_of_type(NodeType.BARRIER)

    def drone_bases(self) -> list[Node]:
        return self.nodes_of_type(NodeType.DRONE_BASE)

    def zones(self) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for node in self._nodes.values():
            grouped.setdefault(node.zone, []).append(node.id)
        return grouped

    def euclidean_distance(self, u: str, v: str) -> float:
        x1, y1 = self._nodes[u].pos
        x2, y2 = self._nodes[v].pos
        return math.hypot(x2 - x1, y2 - y1)

    def manhattan_distance(self, u: str, v: str) -> float:
        x1, y1 = self._nodes[u].pos
        x2, y2 = self._nodes[v].pos
        return abs(x2 - x1) + abs(y2 - y1)

    # ------------------------------------------------------------------
    # Evacuation Route Invariant
    # ------------------------------------------------------------------

    def nodes_reaching_any_exit(self) -> set[str]:
        """Return the set of all traversable nodes that have a valid path to an open EXIT.

        Computed in O(|V| + |E|) via reverse BFS starting from every open EXIT.
        """
        open_exits = [n.id for n in self.exits(only_open=True)]
        visited: set[str] = set(open_exits)
        queue: deque[str] = deque(open_exits)

        while queue:
            curr = queue.popleft()
            for prev_id in self._rev_adj[curr]:
                if prev_id in visited:
                    continue
                if not self._nodes[prev_id].is_traversable:
                    continue
                edge = self._adj[prev_id].get(curr)
                if edge is None or edge.is_blocked:
                    continue
                visited.add(prev_id)
                queue.append(prev_id)

        return visited

    def has_evacuation_route(self, node_id: str) -> bool:
        """Check whether node_id currently has a valid path to at least one EXIT."""
        if node_id not in self._nodes or not self._nodes[node_id].is_traversable:
            return False
        return node_id in self.nodes_reaching_any_exit()

    def shortest_evacuation_path(self, start_id: str) -> list[str] | None:
        """Return a minimum-hop valid evacuation path from start_id to any open EXIT."""
        if start_id not in self._nodes or not self._nodes[start_id].is_traversable:
            return None
        if self._nodes[start_id].node_type == NodeType.EXIT:
            return [start_id]

        visited: set[str] = {start_id}
        parent: dict[str, str | None] = {start_id: None}
        queue: deque[str] = deque([start_id])

        while queue:
            curr = queue.popleft()
            for nbr_id, _ in self.neighbors(curr):
                if nbr_id in visited:
                    continue
                visited.add(nbr_id)
                parent[nbr_id] = curr
                if self._nodes[nbr_id].node_type == NodeType.EXIT:
                    path: list[str] = []
                    node: str | None = nbr_id
                    while node is not None:
                        path.append(node)
                        node = parent[node]
                    path.reverse()
                    return path
                queue.append(nbr_id)

        return None

    def validate_evacuation_invariant(
        self,
        active_positions: Iterable[str] = (),
        strict_all_open_nodes: bool = True,
    ) -> tuple[bool, str]:
        """Verify that the environment guarantees valid evacuation routes.

        Checks:
        1. At least one open EXIT node exists.
        2. Every active agent position is traversable and can reach an EXIT.
        3. If strict_all_open_nodes is True, every currently traversable node in
           the building can reach an EXIT (preventing isolated pockets).
           Otherwise, every traversable drone base and at least one uncollected
           asset (if any exist) must remain able to reach an EXIT.
        """
        open_exits = self.exits(only_open=True)
        if not open_exits:
            return False, "no_open_exit"

        reachable = self.nodes_reaching_any_exit()

        for pos in active_positions:
            if pos not in self._nodes:
                return False, f"unknown_active_position:{pos}"
            if not self._nodes[pos].is_traversable:
                return False, f"blocked_active_position:{pos}"
            if pos not in reachable:
                return False, f"trapped_agent_at:{pos}"

        if strict_all_open_nodes:
            for node in self._nodes.values():
                if node.is_traversable and node.id not in reachable:
                    return False, f"isolated_open_node:{node.id}"
        else:
            for base in self.drone_bases():
                if base.is_traversable and base.id not in reachable:
                    return False, f"isolated_drone_base:{base.id}"
            uncollected = self.assets(only_uncollected=True)
            if uncollected and not any(a.id in reachable for a in uncollected):
                return False, "no_reachable_uncollected_asset"

        return True, "ok"

    # ------------------------------------------------------------------
    # Cloning & serialization
    # ------------------------------------------------------------------

    def clone(self) -> BuildingGraph:
        """Create an independent deep copy of the graph."""
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metadata": dict(self.metadata),
            "topology_version": self.topology_version,
            "nodes": [node.to_dict() for node in self._nodes.values()],
            "edges": [edge.to_dict() for edge in self.all_edges(unique_undirected=False)],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BuildingGraph:
        graph = cls(name=data.get("name", "OmniGuard Complex"), metadata=data.get("metadata"))
        for node_data in data["nodes"]:
            graph.add_node(Node.from_dict(node_data))
        for edge_data in data["edges"]:
            graph.add_edge(
                source=edge_data["source"],
                target=edge_data["target"],
                base_cost=float(edge_data["base_cost"]),
                cost_multiplier=float(edge_data.get("cost_multiplier", 1.0)),
                is_blocked=bool(edge_data.get("is_blocked", False)),
                risk_level=float(edge_data.get("risk_level", 0.0)),
                bidirectional=False,
                metadata=edge_data.get("metadata"),
            )
        graph.topology_version = int(data.get("topology_version", 0))
        return graph