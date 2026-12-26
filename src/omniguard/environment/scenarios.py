"""Scenario generation, difficulty presets, and JSON serialization (Part 1)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any

from .dynamics import DynamicConfig, DynamicEnvironmentManager, ScheduledEvent
from .graph import BuildingGraph
from .models import Asset, AssetDistribution, Difficulty, Node, NodeType


ASSET_CATALOG: tuple[str, ...] = (
    "Quantum Core",
    "Encrypted Vault Drive",
    "Neural Key Module",
    "Bio-Metric Server Blade",
    "Optical Cipher Array",
    "Zero-Day Ledger",
    "Cold-Storage HSM",
    "Master Telemetry Node",
)


@dataclass
class ScenarioConfig:
    """Parameters defining a generated building scenario and its dynamics."""

    name: str
    difficulty: Difficulty
    width: int
    height: int
    wall_ratio: float
    num_exits: int
    num_drone_bases: int
    num_assets: int
    num_charging_stations: int
    num_doors: int
    num_barriers: int
    asset_distribution: AssetDistribution = AssetDistribution.CORE
    varied_edge_costs: bool = True
    dynamic_config: DynamicConfig = field(default_factory=DynamicConfig)
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "difficulty": self.difficulty.value,
            "width": self.width,
            "height": self.height,
            "wall_ratio": self.wall_ratio,
            "num_exits": self.num_exits,
            "num_drone_bases": self.num_drone_bases,
            "num_assets": self.num_assets,
            "num_charging_stations": self.num_charging_stations,
            "num_doors": self.num_doors,
            "num_barriers": self.num_barriers,
            "asset_distribution": self.asset_distribution.value,
            "varied_edge_costs": self.varied_edge_costs,
            "dynamic_config": self.dynamic_config.to_dict(),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScenarioConfig:
        return cls(
            name=data["name"],
            difficulty=Difficulty(data["difficulty"]),
            width=int(data["width"]),
            height=int(data["height"]),
            wall_ratio=float(data["wall_ratio"]),
            num_exits=int(data["num_exits"]),
            num_drone_bases=int(data["num_drone_bases"]),
            num_assets=int(data["num_assets"]),
            num_charging_stations=int(data["num_charging_stations"]),
            num_doors=int(data["num_doors"]),
            num_barriers=int(data["num_barriers"]),
            asset_distribution=AssetDistribution(data.get("asset_distribution", "core")),
            varied_edge_costs=bool(data.get("varied_edge_costs", True)),
            dynamic_config=DynamicConfig.from_dict(data["dynamic_config"]),
            description=data.get("description", ""),
        )


def get_difficulty_preset(
    difficulty: Difficulty,
    asset_distribution: AssetDistribution = AssetDistribution.CORE,
) -> ScenarioConfig:
    """Return a calibrated ScenarioConfig for one of the four difficulty levels."""
    if difficulty == Difficulty.EASY:
        return ScenarioConfig(
            name="OmniGuard Sector Alpha (Easy)",
            difficulty=Difficulty.EASY,
            width=7,
            height=7,
            wall_ratio=0.14,
            num_exits=2,
            num_drone_bases=1,
            num_assets=4,
            num_charging_stations=2,
            num_doors=4,
            num_barriers=2,
            asset_distribution=asset_distribution,
            dynamic_config=DynamicConfig(
                door_toggle_prob=0.05,
                barrier_toggle_prob=0.03,
                charging_outage_prob=0.01,
                edge_congestion_prob=0.10,
                edge_block_prob=0.0,
                new_intruder_spawn_prob=0.0,
                max_dynamic_intruders=0,
                toggle_cooldown=4,
                max_events_per_tick=2,
                min_available_charging_stations=1,
            ),
            description="Small facility with low dynamism and no mid-mission intruder spawns.",
        )

    if difficulty == Difficulty.MEDIUM:
        return ScenarioConfig(
            name="OmniGuard Data Center Beta (Medium)",
            difficulty=Difficulty.MEDIUM,
            width=10,
            height=10,
            wall_ratio=0.17,
            num_exits=3,
            num_drone_bases=2,
            num_assets=7,
            num_charging_stations=3,
            num_doors=8,
            num_barriers=5,
            asset_distribution=asset_distribution,
            dynamic_config=DynamicConfig(
                door_toggle_prob=0.09,
                barrier_toggle_prob=0.06,
                charging_outage_prob=0.03,
                edge_congestion_prob=0.20,
                edge_block_prob=0.08,
                new_intruder_spawn_prob=0.04,
                max_dynamic_intruders=1,
                intruder_spawn_cooldown=15,
                toggle_cooldown=3,
                max_events_per_tick=3,
                min_available_charging_stations=1,
            ),
            description="Mid-size automated facility with regular door/barrier shifts and occasional outages.",
        )

    if difficulty == Difficulty.HARD:
        return ScenarioConfig(
            name="OmniGuard Logistics Hub Gamma (Hard)",
            difficulty=Difficulty.HARD,
            width=14,
            height=14,
            wall_ratio=0.19,
            num_exits=4,
            num_drone_bases=2,
            num_assets=12,
            num_charging_stations=4,
            num_doors=14,
            num_barriers=9,
            asset_distribution=asset_distribution,
            dynamic_config=DynamicConfig(
                door_toggle_prob=0.14,
                barrier_toggle_prob=0.10,
                charging_outage_prob=0.05,
                edge_congestion_prob=0.30,
                edge_block_prob=0.14,
                congestion_multiplier=2.5,
                new_intruder_spawn_prob=0.07,
                max_dynamic_intruders=3,
                intruder_spawn_cooldown=10,
                toggle_cooldown=2,
                max_events_per_tick=5,
                min_available_charging_stations=1,
            ),
            description="Large high-security complex with frequent topology shifts, congestion, and extra intruders.",
        )

    # EXTREME
    return ScenarioConfig(
        name="OmniGuard Fortress Omega (Extreme)",
        difficulty=Difficulty.EXTREME,
        width=18,
        height=18,
        wall_ratio=0.20,
        num_exits=4,
        num_drone_bases=3,
        num_assets=16,
        num_charging_stations=5,
        num_doors=22,
        num_barriers=14,
        asset_distribution=asset_distribution,
        dynamic_config=DynamicConfig(
            door_toggle_prob=0.18,
            barrier_toggle_prob=0.14,
            charging_outage_prob=0.07,
            edge_congestion_prob=0.40,
            edge_block_prob=0.20,
            congestion_multiplier=3.0,
            new_intruder_spawn_prob=0.10,
            max_dynamic_intruders=4,
            intruder_spawn_cooldown=8,
            toggle_cooldown=2,
            max_events_per_tick=7,
            min_available_charging_stations=1,
        ),
        description="Very large, highly volatile facility designed to stress-test coordination and replanning.",
    )


@dataclass
class Scenario:
    """Complete reproducible environment package (graph + dynamic configuration)."""

    name: str
    difficulty: Difficulty
    seed: int
    graph: BuildingGraph
    dynamic_config: DynamicConfig
    scheduled_events: list[ScheduledEvent] = field(default_factory=list)
    description: str = ""

    def create_dynamic_manager(
        self,
        seed_offset: int = 0,
        graph: BuildingGraph | None = None,
    ) -> DynamicEnvironmentManager:
        """Instantiate a fresh seeded DynamicEnvironmentManager for a run."""
        target_graph = graph if graph is not None else self.graph
        return DynamicEnvironmentManager(
            graph=target_graph,
            config=DynamicConfig.from_dict(self.dynamic_config.to_dict()),
            seed=self.seed + seed_offset,
            scheduled_events=list(self.scheduled_events),
        )

    def clone(self) -> Scenario:
        """Deep-copy scenario so multiple experiments can run on the exact same initial state."""
        return Scenario(
            name=self.name,
            difficulty=self.difficulty,
            seed=self.seed,
            graph=self.graph.clone(),
            dynamic_config=DynamicConfig.from_dict(self.dynamic_config.to_dict()),
            scheduled_events=list(self.scheduled_events),
            description=self.description,
        )

    def freeze_dynamics(self, ticks: int) -> Scenario:
        """Return a copy whose dynamics are a fixed schedule of `ticks` ticks.

        The events are generated once, on a clone without agents. Every run of
        the returned scenario therefore attempts the same events at the same
        ticks, whatever the agents do. An event may still be rejected locally
        (e.g. a door with an agent on it), but that no longer changes the
        random draws of later ticks.
        """
        recorder = self.clone()
        manager = recorder.create_dynamic_manager()
        for tick in range(1, ticks + 1):
            manager.step(tick)

        frozen = self.clone()
        frozen.scheduled_events = [
            ScheduledEvent(ev.tick, ev.event_type, ev.target_id, dict(ev.details))
            for ev in manager.event_log
            if ev.applied
        ]
        frozen.dynamic_config = DynamicConfig.from_dict({
            **self.dynamic_config.to_dict(),
            "door_toggle_prob": 0.0,
            "barrier_toggle_prob": 0.0,
            "charging_outage_prob": 0.0,
            "charging_recovery_prob": 0.0,
            "edge_congestion_prob": 0.0,
            "edge_clear_prob": 0.0,
            "edge_block_prob": 0.0,
            "edge_unblock_prob": 0.0,
            "new_intruder_spawn_prob": 0.0,
        })
        return frozen

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "difficulty": self.difficulty.value,
            "seed": self.seed,
            "description": self.description,
            "graph": self.graph.to_dict(),
            "dynamic_config": self.dynamic_config.to_dict(),
            "scheduled_events": [ev.to_dict() for ev in self.scheduled_events],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        return cls(
            name=data["name"],
            difficulty=Difficulty(data["difficulty"]),
            seed=int(data["seed"]),
            description=data.get("description", ""),
            graph=BuildingGraph.from_dict(data["graph"]),
            dynamic_config=DynamicConfig.from_dict(data["dynamic_config"]),
            scheduled_events=[
                ScheduledEvent.from_dict(ev) for ev in data.get("scheduled_events", [])
            ],
        )

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> Scenario:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


class ScenarioGenerator:
    """Procedural generator of realistic, cyclic, evacuation-safe building graphs."""

    @classmethod
    def from_difficulty(
        cls,
        difficulty: Difficulty,
        seed: int = 42,
        asset_distribution: AssetDistribution = AssetDistribution.CORE,
    ) -> Scenario:
        config = get_difficulty_preset(difficulty, asset_distribution=asset_distribution)
        return cls.generate(config, seed=seed)

    @classmethod
    def generate(cls, config: ScenarioConfig, seed: int = 42) -> Scenario:
        rng = random.Random(seed)
        w, h = config.width, config.height
        if w < 5 or h < 5:
            raise ValueError("Grid dimensions must be at least 5x5")

        # 1. Start with full grid of walkable cells
        walkable: set[tuple[int, int]] = {(x, y) for y in range(h) for x in range(w)}

        # 2. Carve internal walls while preserving connectivity and loop redundancy (degree >= 2)
        target_walls = int(w * h * config.wall_ratio)
        interior_candidates = [
            (x, y) for y in range(1, h - 1) for x in range(1, w - 1)
        ]
        rng.shuffle(interior_candidates)

        carved = 0
        for cell in interior_candidates:
            if carved >= target_walls:
                break
            if cls._can_carve_wall(walkable, cell):
                walkable.remove(cell)
                carved += 1

        # 3. Build initial corridor graph with spatial zones
        graph = BuildingGraph(
            name=config.name,
            metadata={
                "width": w,
                "height": h,
                "difficulty": config.difficulty.value,
                "seed": seed,
                "asset_distribution": config.asset_distribution.value,
                "walls": w * h - len(walkable),
            },
        )

        coord_to_id: dict[tuple[int, int], str] = {}
        for x, y in sorted(walkable, key=lambda c: (c[1], c[0])):
            node_id = f"N_{x}_{y}"
            coord_to_id[(x, y)] = node_id
            zone = cls._assign_zone(x, y, w, h)
            graph.add_node(
                Node(
                    id=node_id,
                    node_type=NodeType.CORRIDOR,
                    pos=(float(x), float(y)),
                    zone=zone,
                )
            )

        # 4. Connect 4-neighbors with admissible edge costs (>= 1.0) and corridor risk
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        max_center_dist = math.hypot(cx, cy) or 1.0
        for (x, y), u_id in coord_to_id.items():
            for dx, dy in ((1, 0), (0, 1)):
                nbr = (x + dx, y + dy)
                if nbr not in coord_to_id:
                    continue
                v_id = coord_to_id[nbr]
                if config.varied_edge_costs:
                    # Standard corridor (1.0), security corridor (1.5), tight passage (2.0)
                    base_cost = rng.choices([1.0, 1.5, 2.0], weights=[0.65, 0.25, 0.10], k=1)[0]
                else:
                    base_cost = 1.0
                mid_x, mid_y = x + dx * 0.5, y + dy * 0.5
                proximity_to_core = 1.0 - (math.hypot(mid_x - cx, mid_y - cy) / max_center_dist)
                risk_level = round(max(0.0, min(1.0, 0.1 + 0.4 * proximity_to_core + rng.uniform(-0.05, 0.05))), 3)
                graph.add_edge(
                    u_id,
                    v_id,
                    base_cost=base_cost,
                    risk_level=risk_level,
                    bidirectional=True,
                )

        used_ids: set[str] = set()

        # 5. Place EXIT nodes well-separated around the perimeter
        perimeter_ids = [
            coord_to_id[(x, y)]
            for (x, y) in sorted(walkable)
            if x in (0, w - 1) or y in (0, h - 1)
        ]
        exit_ids = cls._select_spread_nodes(graph, perimeter_ids, config.num_exits, rng)
        for nid in exit_ids:
            graph.get_node(nid).node_type = NodeType.EXIT
            used_ids.add(nid)

        # 6. Place DRONE_BASE nodes near central hubs
        non_exit_ids = [n.id for n in graph.all_nodes() if n.id not in used_ids]
        non_exit_ids.sort(key=lambda nid: cls._dist_to_point(graph.get_node(nid).pos, (cx, cy)))
        base_pool = non_exit_ids[: max(config.num_drone_bases * 4, 8)]
        base_ids = cls._select_spread_nodes(graph, base_pool, config.num_drone_bases, rng)
        for nid in base_ids:
            graph.get_node(nid).node_type = NodeType.DRONE_BASE
            used_ids.add(nid)

        # 7. Place CHARGING_STATION nodes spread across the facility
        available_ids = [n.id for n in graph.all_nodes() if n.id not in used_ids]
        charging_ids = cls._select_spread_nodes(
            graph, available_ids, config.num_charging_stations, rng
        )
        for nid in charging_ids:
            node = graph.get_node(nid)
            node.node_type = NodeType.CHARGING_STATION
            node.charge_rate = rng.choice([15.0, 20.0, 25.0])
            node.charge_capacity = rng.choice([1, 2])
            node.is_available = True
            used_ids.add(nid)

        # 8. Place ASSET nodes according to requested geographic distribution
        available_ids = [n.id for n in graph.all_nodes() if n.id not in used_ids]
        asset_ids = cls._select_asset_nodes(
            graph, available_ids, config.num_assets, config.asset_distribution, (cx, cy), rng
        )
        for idx, nid in enumerate(asset_ids, start=1):
            node = graph.get_node(nid)
            node.node_type = NodeType.ASSET
            # Deeper assets closer to core carry higher value
            dist_norm = cls._dist_to_point(node.pos, (cx, cy)) / max_center_dist
            value = round(150.0 + (1.0 - dist_norm) * 350.0 + rng.uniform(-25.0, 25.0), 1)
            weight = round(rng.uniform(1.0, 3.0), 1)
            asset_label = ASSET_CATALOG[(idx - 1) % len(ASSET_CATALOG)]
            node.asset = Asset(
                asset_id=f"A{idx:02d}",
                name=f"{asset_label} #{idx}",
                value=max(50.0, value),
                weight=weight,
            )
            used_ids.add(nid)

        # 9. Place DOOR nodes on zone transitions / degree 2-3 corridors that preserve evacuation when closed
        corridor_candidates = [
            n.id for n in graph.all_nodes() if n.id not in used_ids
        ]
        door_candidates = sorted(
            corridor_candidates,
            key=lambda nid: (
                0 if cls._is_zone_boundary(graph, nid) else 1,
                abs(len(graph.neighbors(nid)) - 2.5),
                rng.random(),
            ),
        )
        doors_placed = 0
        for nid in door_candidates:
            if doors_placed >= config.num_doors:
                break
            if cls._is_safe_dynamic_obstacle(graph, nid):
                node = graph.get_node(nid)
                node.node_type = NodeType.DOOR
                node.dynamic_volatility = round(rng.uniform(0.3, 0.9), 2)
                used_ids.add(nid)
                doors_placed += 1

        # 10. Place BARRIER nodes on high-connectivity corridors that preserve evacuation when activated
        barrier_candidates = [
            n.id for n in graph.all_nodes() if n.id not in used_ids
        ]
        barrier_candidates.sort(
            key=lambda nid: (
                -len(graph.neighbors(nid)),
                cls._dist_to_point(graph.get_node(nid).pos, (cx, cy)),
                rng.random(),
            )
        )
        barriers_placed = 0
        for nid in barrier_candidates:
            if barriers_placed >= config.num_barriers:
                break
            if cls._is_safe_dynamic_obstacle(graph, nid):
                node = graph.get_node(nid)
                node.node_type = NodeType.BARRIER
                node.dynamic_volatility = round(rng.uniform(0.2, 0.8), 2)
                used_ids.add(nid)
                barriers_placed += 1

        # Reset topology_version to 0 at clean initial scenario state
        graph.topology_version = 0

        valid, reason = graph.validate_evacuation_invariant(strict_all_open_nodes=True)
        if not valid:
            raise RuntimeError(f"Generated scenario violated evacuation invariant: {reason}")

        return Scenario(
            name=config.name,
            difficulty=config.difficulty,
            seed=seed,
            graph=graph,
            dynamic_config=DynamicConfig.from_dict(config.dynamic_config.to_dict()),
            description=config.description,
        )

    # ------------------------------------------------------------------
    # Internal placement helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _grid_neighbors(cell: tuple[int, int], walkable: set[tuple[int, int]]) -> list[tuple[int, int]]:
        x, y = cell
        return [
            n for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if n in walkable
        ]

    @classmethod
    def _can_carve_wall(cls, walkable: set[tuple[int, int]], candidate: tuple[int, int]) -> bool:
        """Allow carving a wall only if connectivity and cycle redundancy (degree >= 2) hold."""
        if candidate not in walkable:
            return False

        # Temporarily remove candidate
        walkable.remove(candidate)
        try:
            # Check neighbors don't drop below degree 2 (prevents dead-end traps)
            for nbr in cls._grid_neighbors(candidate, walkable):
                if len(cls._grid_neighbors(nbr, walkable)) < 2:
                    return False

            # Check global connectivity via BFS
            start = next(iter(walkable))
            visited = {start}
            queue: deque[tuple[int, int]] = deque([start])
            while queue:
                curr = queue.popleft()
                for nbr in cls._grid_neighbors(curr, walkable):
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append(nbr)
            return len(visited) == len(walkable)
        finally:
            walkable.add(candidate)

    @staticmethod
    def _assign_zone(x: int, y: int, width: int, height: int) -> str:
        cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
        if width >= 8 and height >= 8:
            if abs(x - cx) <= width * 0.22 and abs(y - cy) <= height * 0.22:
                return "Z_CORE"
        ns = "N" if y < height / 2.0 else "S"
        ew = "W" if x < width / 2.0 else "E"
        return f"Z_{ns}{ew}"

    @staticmethod
    def _dist_to_point(pos: tuple[float, float], point: tuple[float, float]) -> float:
        return math.hypot(pos[0] - point[0], pos[1] - point[1])

    @staticmethod
    def _select_spread_nodes(
        graph: BuildingGraph,
        candidates: list[str],
        count: int,
        rng: random.Random,
    ) -> list[str]:
        """Greedy farthest-point selection for balanced spatial coverage."""
        if not candidates or count <= 0:
            return []
        pool = list(candidates)
        if len(pool) <= count:
            return pool

        chosen = [rng.choice(pool)]
        pool.remove(chosen[0])

        while len(chosen) < count and pool:
            best = max(
                pool,
                key=lambda nid: (
                    min(graph.euclidean_distance(nid, c) for c in chosen),
                    rng.random(),
                ),
            )
            chosen.append(best)
            pool.remove(best)
        return chosen

    @classmethod
    def _select_asset_nodes(
        cls,
        graph: BuildingGraph,
        candidates: list[str],
        count: int,
        distribution: AssetDistribution,
        center: tuple[float, float],
        rng: random.Random,
    ) -> list[str]:
        if not candidates or count <= 0:
            return []
        if len(candidates) <= count:
            return list(candidates)

        if distribution == AssetDistribution.SPREAD:
            return cls._select_spread_nodes(graph, candidates, count, rng)

        if distribution == AssetDistribution.CORE:
            ordered = sorted(
                candidates,
                key=lambda nid: (
                    cls._dist_to_point(graph.get_node(nid).pos, center),
                    rng.random(),
                ),
            )
            pool = ordered[: min(len(ordered), max(count * 3, count + 4))]
            return cls._select_spread_nodes(graph, pool, count, rng)

        # CLUSTERED: pick 1-2 vault anchors and cluster assets nearby
        num_clusters = 1 if count <= 5 else 2
        anchors = cls._select_spread_nodes(graph, candidates, num_clusters, rng)
        chosen: list[str] = []
        remaining = list(candidates)
        for i in range(count):
            anchor = anchors[i % len(anchors)]
            best = min(
                remaining,
                key=lambda nid: (graph.euclidean_distance(nid, anchor), rng.random()),
            )
            chosen.append(best)
            remaining.remove(best)
        return chosen

    @staticmethod
    def _is_zone_boundary(graph: BuildingGraph, node_id: str) -> bool:
        zone = graph.get_node(node_id).zone
        return any(graph.get_node(nbr).zone != zone for nbr, _ in graph.neighbors(node_id))

    @staticmethod
    def _is_safe_dynamic_obstacle(graph: BuildingGraph, node_id: str) -> bool:
        """Check whether blocking node_id individually still leaves all other nodes able to evacuate."""
        prev_version = graph.topology_version
        graph.set_node_blocked(node_id, True)
        valid, _ = graph.validate_evacuation_invariant(strict_all_open_nodes=True)
        graph.set_node_blocked(node_id, False)
        graph.topology_version = prev_version
        return valid
