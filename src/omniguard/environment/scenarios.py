"""Difficulty presets and random generation of buildings."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import random

from .dynamics import DynamicConfig, DynamicEnvironmentManager
from .graph import BuildingGraph
from .models import Asset, AssetDistribution, Difficulty, DynamicEvent, Node, NodeType


@dataclass(frozen=True)
class Preset:
    name: str
    width: int
    height: int
    wall_ratio: float
    num_exits: int
    num_drone_bases: int
    num_assets: int
    num_charging_stations: int
    num_doors: int
    num_barriers: int
    dynamics: DynamicConfig


PRESETS = {
    Difficulty.EASY: Preset(
        "OmniGuard Sector Alpha (Easy)", 7, 7, 0.14,
        num_exits=2, num_drone_bases=1, num_assets=4, num_charging_stations=2,
        num_doors=4, num_barriers=2,
        dynamics=DynamicConfig(
            door_toggle_prob=0.05, barrier_toggle_prob=0.03, charging_outage_prob=0.01,
            edge_congestion_prob=0.10, edge_block_prob=0.0, new_intruder_spawn_prob=0.0,
            max_events_per_tick=2, toggle_cooldown=4, max_dynamic_intruders=0,
        ),
    ),
    Difficulty.MEDIUM: Preset(
        "OmniGuard Data Center Beta (Medium)", 10, 10, 0.17,
        num_exits=3, num_drone_bases=2, num_assets=7, num_charging_stations=3,
        num_doors=8, num_barriers=5,
        dynamics=DynamicConfig(
            door_toggle_prob=0.09, barrier_toggle_prob=0.06, charging_outage_prob=0.03,
            edge_congestion_prob=0.20, edge_block_prob=0.08, new_intruder_spawn_prob=0.04,
            max_events_per_tick=3, toggle_cooldown=3,
            max_dynamic_intruders=1, intruder_spawn_cooldown=15,
        ),
    ),
    Difficulty.HARD: Preset(
        "OmniGuard Logistics Hub Gamma (Hard)", 14, 14, 0.19,
        num_exits=4, num_drone_bases=2, num_assets=12, num_charging_stations=4,
        num_doors=14, num_barriers=9,
        dynamics=DynamicConfig(
            door_toggle_prob=0.14, barrier_toggle_prob=0.10, charging_outage_prob=0.05,
            edge_congestion_prob=0.30, edge_block_prob=0.14, new_intruder_spawn_prob=0.07,
            congestion_multiplier=2.5, max_events_per_tick=5, toggle_cooldown=2,
            max_dynamic_intruders=3, intruder_spawn_cooldown=10,
        ),
    ),
    Difficulty.EXTREME: Preset(
        "OmniGuard Fortress Omega (Extreme)", 18, 18, 0.20,
        num_exits=4, num_drone_bases=3, num_assets=16, num_charging_stations=5,
        num_doors=22, num_barriers=14,
        dynamics=DynamicConfig(
            door_toggle_prob=0.18, barrier_toggle_prob=0.14, charging_outage_prob=0.07,
            edge_congestion_prob=0.40, edge_block_prob=0.20, new_intruder_spawn_prob=0.10,
            congestion_multiplier=3.0, max_events_per_tick=7, toggle_cooldown=2,
            max_dynamic_intruders=4, intruder_spawn_cooldown=8,
        ),
    ),
}


@dataclass
class Scenario:
    """A building and how it changes: at random, or following `scheduled_events`."""

    seed: int
    graph: BuildingGraph
    dynamics: DynamicConfig
    scheduled_events: list[DynamicEvent] = field(default_factory=list)

    def create_dynamic_manager(self) -> DynamicEnvironmentManager:
        return DynamicEnvironmentManager(
            self.graph, self.dynamics, self.seed, self.scheduled_events
        )

    def clone(self) -> Scenario:
        return replace(self, graph=self.graph.clone())

    def freeze_dynamics(self, ticks: int) -> Scenario:
        """Return a copy whose events are drawn now, for the first `ticks` ticks.

        They are generated on a building without agents, so every run attempts
        the same events at the same ticks, whatever the agents do. An event may
        still be rejected in a run (e.g. a door with an agent on it).
        """
        manager = self.clone().create_dynamic_manager()
        for tick in range(1, ticks + 1):
            manager.step(tick)
        return replace(
            self.clone(),
            dynamics=self.dynamics.without_random_events(),
            scheduled_events=[event for event in manager.event_log if event.applied],
        )


def generate_scenario(
    difficulty: Difficulty,
    seed: int = 42,
    asset_distribution: AssetDistribution = AssetDistribution.CORE,
    intruder_profiles: tuple[str, ...] = ("opportunist", "evasive"),
) -> Scenario:
    """Build a random grid with loops, where everybody can always evacuate.

    One intruder of each profile is there from the start. Those who enter later
    have one of the same profiles.
    """
    preset, rng = PRESETS[difficulty], random.Random(seed)
    last_x, last_y = preset.width - 1, preset.height - 1
    centre = (last_x / 2, last_y / 2)
    radius = math.hypot(*centre)
    graph = _build_corridors(preset, centre, radius, rng)

    def free() -> list[Node]:
        return graph.nodes_of_type(NodeType.CORRIDOR)

    def off_centre(node: Node) -> float:
        return math.dist(node.pos, centre)

    # Exits on the perimeter, drone bases near the centre, charging stations everywhere.
    perimeter = [n for n in free() if n.pos[0] in (0, last_x) or n.pos[1] in (0, last_y)]
    for node in _spread(sorted(perimeter, key=lambda n: n.pos), preset.num_exits, rng):
        node.node_type = NodeType.EXIT
    central = sorted(free(), key=off_centre)[: max(preset.num_drone_bases * 4, 8)]
    for node in _spread(central, preset.num_drone_bases, rng):
        node.node_type = NodeType.DRONE_BASE
    for node in _spread(free(), preset.num_charging_stations, rng):
        node.node_type = NodeType.CHARGING_STATION
        node.charge_rate = rng.choice([15.0, 20.0, 25.0])
        node.charge_capacity = rng.choice([1, 2])

    # Assets are worth more near the centre.
    for node in _choose_assets(free(), preset.num_assets, asset_distribution, off_centre, rng):
        value = 150.0 + (1.0 - off_centre(node) / radius) * 350.0 + rng.uniform(-25.0, 25.0)
        node.node_type = NodeType.ASSET
        node.asset = Asset(round(value, 1), weight=round(rng.uniform(1.0, 3.0), 1))

    # Doors go between zones and barriers where most corridors meet.
    def degree(node: Node) -> int:
        return len(graph.neighbors(node.id))

    def inside_zone(node: Node) -> bool:
        return all(graph.get_node(nbr).zone == node.zone for nbr, _ in graph.neighbors(node.id))

    doors = sorted(free(), key=lambda n: (inside_zone(n), abs(degree(n) - 2.5), rng.random()))
    _place_obstacles(graph, doors, preset.num_doors, NodeType.DOOR, (0.3, 0.9), rng)
    barriers = sorted(free(), key=lambda n: (-degree(n), off_centre(n), rng.random()))
    _place_obstacles(graph, barriers, preset.num_barriers, NodeType.BARRIER, (0.2, 0.8), rng)
    return Scenario(seed, graph, replace(preset.dynamics, intruder_profiles=intruder_profiles))


def _build_corridors(preset: Preset, centre, radius: float, rng) -> BuildingGraph:
    """Grid without the inner walls; corridors near the centre are riskier."""
    w, h, (cx, cy) = preset.width, preset.height, centre
    cells = _carve_walls(w, h, int(w * h * preset.wall_ratio), rng)
    cells = sorted(cells, key=lambda c: (c[1], c[0]))  # row by row
    graph = BuildingGraph(preset.name)
    ids = {(x, y): f"N_{x}_{y}" for x, y in cells}
    for x, y in cells:
        zone = f"Z_{'N' if y < h / 2 else 'S'}{'W' if x < w / 2 else 'E'}"
        if w >= 8 and abs(x - cx) <= w * 0.22 and abs(y - cy) <= h * 0.22:
            zone = "Z_CORE"
        graph.add_node(Node(ids[x, y], NodeType.CORRIDOR, (float(x), float(y)), zone))
    for x, y in cells:
        for dx, dy in ((1, 0), (0, 1)):
            if (x + dx, y + dy) in ids:
                # Normal corridor, security corridor or tight passage.
                cost = rng.choices([1.0, 1.5, 2.0], weights=[0.65, 0.25, 0.10])[0]
                off_centre = math.hypot(x + dx * 0.5 - cx, y + dy * 0.5 - cy)
                risk = 0.1 + 0.4 * (1.0 - off_centre / radius) + rng.uniform(-0.05, 0.05)
                graph.add_edge(ids[x, y], ids[x + dx, y + dy], cost, round(risk, 3))
    return graph


def _carve_walls(w: int, h: int, walls: int, rng) -> set[tuple[int, int]]:
    """Remove inner cells at random, keeping the rest connected and without dead ends."""
    cells = {(x, y) for y in range(h) for x in range(w)}

    def around(cell) -> list:
        x, y = cell
        return [c for c in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if c in cells]

    def connected() -> bool:
        visited, pending = {(0, 0)}, [(0, 0)]
        while pending:
            for cell in around(pending.pop()):
                if cell not in visited:
                    visited.add(cell)
                    pending.append(cell)
        return len(visited) == len(cells)

    inner = [(x, y) for y in range(1, h - 1) for x in range(1, w - 1)]
    rng.shuffle(inner)
    for cell in inner:
        if walls == 0:
            break
        cells.remove(cell)
        if all(len(around(c)) >= 2 for c in around(cell)) and connected():
            walls -= 1
        else:
            cells.add(cell)
    return cells


def _spread(pool: list[Node], count: int, rng) -> list[Node]:
    """Pick nodes far from each other (each one is the farthest from those chosen)."""
    chosen = [rng.choice(pool)]
    while len(chosen) < count:
        rest = [n for n in pool if n not in chosen]
        chosen.append(max(
            rest, key=lambda n: (min(math.dist(n.pos, c.pos) for c in chosen), rng.random())
        ))
    return chosen


def _choose_assets(pool: list[Node], count: int, distribution, off_centre, rng) -> list[Node]:
    if distribution == AssetDistribution.SPREAD:
        return _spread(pool, count, rng)
    if distribution == AssetDistribution.CORE:
        pool = sorted(pool, key=lambda n: (off_centre(n), rng.random()))
        return _spread(pool[: max(count * 3, count + 4)], count, rng)
    # Clustered: grow one or two groups around distant anchors.
    anchors = _spread(pool, 1 if count <= 5 else 2, rng)
    chosen: list[Node] = []
    for i in range(count):
        anchor = anchors[i % len(anchors)]
        rest = [n for n in pool if n not in chosen]
        chosen.append(min(rest, key=lambda n: (math.dist(n.pos, anchor.pos), rng.random())))
    return chosen


def _place_obstacles(graph, candidates: list[Node], count: int, node_type, volatility, rng) -> None:
    """Turn the first `count` candidates that can close safely into doors or barriers."""
    for node in candidates:
        if count == 0:
            break
        node.is_blocked = True
        safe = graph.evacuation_ok()
        node.is_blocked = False
        if safe:
            node.node_type = node_type
            node.dynamic_volatility = round(rng.uniform(*volatility), 2)
            count -= 1
