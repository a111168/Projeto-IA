"""Dynamic environment manager for topology changes and runtime events (Part 1)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
import random
from typing import Any

from .graph import BuildingGraph
from .models import DynamicEvent, EventType, NodeType


@dataclass
class DynamicConfig:
    """Configuration controlling stochastic dynamic events per simulation tick."""

    door_toggle_prob: float = 0.08
    barrier_toggle_prob: float = 0.06
    charging_outage_prob: float = 0.03
    charging_recovery_prob: float = 0.25
    edge_congestion_prob: float = 0.20
    edge_clear_prob: float = 0.25
    congestion_multiplier: float = 2.0
    edge_block_prob: float = 0.08
    edge_unblock_prob: float = 0.30
    new_intruder_spawn_prob: float = 0.05
    max_dynamic_intruders: int = 2
    intruder_spawn_cooldown: int = 12
    intruder_profiles: tuple[str, ...] = ("opportunist", "evasive")
    toggle_cooldown: int = 3
    max_events_per_tick: int = 4
    min_available_charging_stations: int = 1
    strict_evacuation_invariant: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "door_toggle_prob": self.door_toggle_prob,
            "barrier_toggle_prob": self.barrier_toggle_prob,
            "charging_outage_prob": self.charging_outage_prob,
            "charging_recovery_prob": self.charging_recovery_prob,
            "edge_congestion_prob": self.edge_congestion_prob,
            "edge_clear_prob": self.edge_clear_prob,
            "congestion_multiplier": self.congestion_multiplier,
            "edge_block_prob": self.edge_block_prob,
            "edge_unblock_prob": self.edge_unblock_prob,
            "new_intruder_spawn_prob": self.new_intruder_spawn_prob,
            "max_dynamic_intruders": self.max_dynamic_intruders,
            "intruder_spawn_cooldown": self.intruder_spawn_cooldown,
            "intruder_profiles": list(self.intruder_profiles),
            "toggle_cooldown": self.toggle_cooldown,
            "max_events_per_tick": self.max_events_per_tick,
            "min_available_charging_stations": self.min_available_charging_stations,
            "strict_evacuation_invariant": self.strict_evacuation_invariant,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DynamicConfig:
        payload = dict(data)
        if "intruder_profiles" in payload:
            payload["intruder_profiles"] = tuple(payload["intruder_profiles"])
        return cls(**payload)


@dataclass(frozen=True)
class ScheduledEvent:
    """A deterministic event scheduled to trigger at a specific simulation tick."""

    tick: int
    event_type: EventType
    target_id: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "event_type": self.event_type.value,
            "target_id": self.target_id,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScheduledEvent:
        return cls(
            tick=int(data["tick"]),
            event_type=EventType(data["event_type"]),
            target_id=data["target_id"],
            details=dict(data.get("details", {})),
        )


class DynamicEnvironmentManager:
    """Applies scheduled and stochastic dynamic changes while preserving invariants.

    Guarantees that no applied event traps an active agent or violates the
    building's evacuation route invariant. Every attempted event (applied or
    rejected) is recorded in `event_log` for experimental analysis.
    """

    def __init__(
        self,
        graph: BuildingGraph,
        config: DynamicConfig | None = None,
        seed: int | None = None,
        scheduled_events: Iterable[ScheduledEvent] = (),
    ) -> None:
        self.graph = graph
        self.config = config if config is not None else DynamicConfig()
        self.seed = seed
        self._rng = random.Random(seed)
        self._scheduled: dict[int, list[ScheduledEvent]] = {}
        for ev in scheduled_events:
            self.schedule_event(ev)

        self.event_log: list[DynamicEvent] = []
        self._cooldown_until: dict[str, int] = {}
        self._dynamic_intruders_spawned: int = 0
        self._last_intruder_spawn_tick: int = -10**9

    def schedule_event(self, event: ScheduledEvent) -> None:
        """Schedule a deterministic event for a given tick."""
        self._scheduled.setdefault(event.tick, []).append(event)

    def step(
        self,
        tick: int,
        active_positions: Iterable[str] = (),
    ) -> list[DynamicEvent]:
        """Advance the dynamic environment by one simulation tick.

        Args:
            tick: Current discrete simulation tick.
            active_positions: Node IDs currently occupied by agents (drones/intruders).
                Doors/barriers will never close on top of occupied nodes, and no
                change is allowed to disconnect any active agent from exits.

        Returns:
            List of DynamicEvent instances recorded during this tick.
        """
        occupied = set(active_positions)
        tick_events: list[DynamicEvent] = []

        # 1. Execute deterministic scheduled events first
        for scheduled in self._scheduled.get(tick, []):
            ev = self.apply_event(
                tick=tick,
                event_type=scheduled.event_type,
                target_id=scheduled.target_id,
                active_positions=occupied,
                details=scheduled.details,
            )
            tick_events.append(ev)

        # 2. Generate stochastic dynamic events (capped by max_events_per_tick)
        applied_stochastic = 0
        max_stochastic = self.config.max_events_per_tick

        def can_emit_more() -> bool:
            return applied_stochastic < max_stochastic

        # 2a. Doors
        doors = self.graph.doors()
        self._rng.shuffle(doors)
        for door in doors:
            if not can_emit_more():
                break
            if tick < self._cooldown_until.get(door.id, 0):
                continue
            prob = self.config.door_toggle_prob * (0.5 + door.dynamic_volatility)
            if self._rng.random() < prob:
                ev_type = EventType.DOOR_OPENED if door.is_blocked else EventType.DOOR_CLOSED
                ev = self.apply_event(tick, ev_type, door.id, occupied)
                tick_events.append(ev)
                if ev.applied:
                    applied_stochastic += 1

        # 2b. Security barriers
        barriers = self.graph.barriers()
        self._rng.shuffle(barriers)
        for barrier in barriers:
            if not can_emit_more():
                break
            if tick < self._cooldown_until.get(barrier.id, 0):
                continue
            prob = self.config.barrier_toggle_prob * (0.5 + barrier.dynamic_volatility)
            if self._rng.random() < prob:
                ev_type = (
                    EventType.BARRIER_DEACTIVATED
                    if barrier.is_blocked
                    else EventType.BARRIER_ACTIVATED
                )
                ev = self.apply_event(tick, ev_type, barrier.id, occupied)
                tick_events.append(ev)
                if ev.applied:
                    applied_stochastic += 1

        # 2c. Charging station availability
        stations = self.graph.charging_stations(only_available=False)
        self._rng.shuffle(stations)
        for station in stations:
            if not can_emit_more():
                break
            if tick < self._cooldown_until.get(station.id, 0):
                continue
            if station.is_available:
                if self._rng.random() < self.config.charging_outage_prob:
                    ev = self.apply_event(
                        tick, EventType.CHARGING_STATION_DISABLED, station.id, occupied
                    )
                    tick_events.append(ev)
                    if ev.applied:
                        applied_stochastic += 1
            else:
                if self._rng.random() < self.config.charging_recovery_prob:
                    ev = self.apply_event(
                        tick, EventType.CHARGING_STATION_ENABLED, station.id, occupied
                    )
                    tick_events.append(ev)
                    if ev.applied:
                        applied_stochastic += 1

        # 2d. Edge congestion & temporary corridor blocks
        # Recovery rolls per affected edge (expected duration = 1 / clear_prob ticks);
        # new congestion/blocks use scale-invariant per-tick rolls weighted by edge risk.
        edges = self.graph.all_edges(unique_undirected=True)
        self._rng.shuffle(edges)

        clear_edges = []
        for edge in edges:
            edge_key = self._edge_key(edge.source, edge.target)
            if tick < self._cooldown_until.get(edge_key, 0):
                continue
            if edge.is_blocked:
                if can_emit_more() and self._rng.random() < self.config.edge_unblock_prob:
                    ev = self.apply_event(tick, EventType.EDGE_UNBLOCKED, edge_key, occupied)
                    tick_events.append(ev)
                    if ev.applied:
                        applied_stochastic += 1
            elif edge.cost_multiplier > 1.0:
                if can_emit_more() and self._rng.random() < self.config.edge_clear_prob:
                    ev = self.apply_event(tick, EventType.EDGE_CLEARED, edge_key, occupied)
                    tick_events.append(ev)
                    if ev.applied:
                        applied_stochastic += 1
            else:
                clear_edges.append(edge)

        if clear_edges and can_emit_more() and self._rng.random() < self.config.edge_congestion_prob:
            weights = [0.2 + e.risk_level for e in clear_edges]
            chosen = self._rng.choices(clear_edges, weights=weights, k=1)[0]
            edge_key = self._edge_key(chosen.source, chosen.target)
            ev = self.apply_event(
                tick,
                EventType.EDGE_CONGESTED,
                edge_key,
                occupied,
                details={"multiplier": self.config.congestion_multiplier},
            )
            tick_events.append(ev)
            if ev.applied:
                applied_stochastic += 1
                clear_edges.remove(chosen)

        if clear_edges and can_emit_more() and self._rng.random() < self.config.edge_block_prob:
            weights = [0.2 + e.risk_level for e in clear_edges]
            chosen = self._rng.choices(clear_edges, weights=weights, k=1)[0]
            edge_key = self._edge_key(chosen.source, chosen.target)
            ev = self.apply_event(tick, EventType.EDGE_BLOCKED, edge_key, occupied)
            tick_events.append(ev)
            if ev.applied:
                applied_stochastic += 1

        # 2e. Dynamic appearance of new intruders during a mission
        # Evaluated independently of topology max_events_per_tick so spawns are never starved.
        if (
            self._dynamic_intruders_spawned < self.config.max_dynamic_intruders
            and (tick - self._last_intruder_spawn_tick) >= self.config.intruder_spawn_cooldown
            and self._rng.random() < self.config.new_intruder_spawn_prob
        ):
            open_exits = self.graph.exits(only_open=True)
            if open_exits:
                spawn_exit = self._rng.choice(open_exits)
                profile = self._rng.choice(self.config.intruder_profiles)
                ev = self.apply_event(
                    tick=tick,
                    event_type=EventType.NEW_INTRUDER_SPAWN,
                    target_id=spawn_exit.id,
                    active_positions=occupied,
                    details={
                        "profile": profile,
                        "spawn_index": self._dynamic_intruders_spawned + 1,
                    },
                )
                tick_events.append(ev)

        return tick_events

    def apply_event(
        self,
        tick: int,
        event_type: EventType,
        target_id: str,
        active_positions: Iterable[str] = (),
        details: dict[str, Any] | None = None,
    ) -> DynamicEvent:
        """Attempt to apply a single dynamic event transactionally."""
        occupied = set(active_positions)
        event_details = dict(details) if details else {}

        if event_type in (EventType.DOOR_CLOSED, EventType.BARRIER_ACTIVATED):
            return self._apply_node_block_change(
                tick, event_type, target_id, blocked=True, occupied=occupied, details=event_details
            )

        if event_type in (EventType.DOOR_OPENED, EventType.BARRIER_DEACTIVATED):
            return self._apply_node_block_change(
                tick, event_type, target_id, blocked=False, occupied=occupied, details=event_details
            )

        if event_type == EventType.CHARGING_STATION_DISABLED:
            return self._apply_charging_change(
                tick, event_type, target_id, available=False, details=event_details
            )

        if event_type == EventType.CHARGING_STATION_ENABLED:
            return self._apply_charging_change(
                tick, event_type, target_id, available=True, details=event_details
            )

        if event_type in (EventType.EDGE_BLOCKED, EventType.EDGE_UNBLOCKED):
            return self._apply_edge_block_change(
                tick,
                event_type,
                target_id,
                blocked=(event_type == EventType.EDGE_BLOCKED),
                occupied=occupied,
                details=event_details,
            )

        if event_type in (EventType.EDGE_CONGESTED, EventType.EDGE_CLEARED):
            multiplier = (
                float(event_details.get("multiplier", self.config.congestion_multiplier))
                if event_type == EventType.EDGE_CONGESTED
                else 1.0
            )
            return self._apply_edge_cost_change(
                tick, event_type, target_id, multiplier=multiplier, details=event_details
            )

        if event_type == EventType.NEW_INTRUDER_SPAWN:
            return self._apply_intruder_spawn(tick, target_id, details=event_details)

        return self._record(
            DynamicEvent(
                tick=tick,
                event_type=event_type,
                target_id=target_id,
                applied=False,
                reason=f"unsupported_event_type:{event_type}",
                details=event_details,
            )
        )

    # ------------------------------------------------------------------
    # Internal transactional handlers
    # ------------------------------------------------------------------

    def _apply_node_block_change(
        self,
        tick: int,
        event_type: EventType,
        node_id: str,
        blocked: bool,
        occupied: set[str],
        details: dict[str, Any],
    ) -> DynamicEvent:
        if not self.graph.has_node(node_id):
            return self._record(
                DynamicEvent(tick, event_type, node_id, False, "unknown_node", details)
            )
        node = self.graph.get_node(node_id)
        expected_type = (
            NodeType.DOOR
            if event_type in (EventType.DOOR_CLOSED, EventType.DOOR_OPENED)
            else NodeType.BARRIER
        )
        if node.node_type != expected_type:
            return self._record(
                DynamicEvent(
                    tick,
                    event_type,
                    node_id,
                    False,
                    f"node_type_mismatch:{node.node_type.value}",
                    details,
                )
            )
        if node.is_blocked == blocked:
            return self._record(
                DynamicEvent(tick, event_type, node_id, False, "no_state_change", details)
            )
        if blocked and node_id in occupied:
            return self._record(
                DynamicEvent(tick, event_type, node_id, False, "occupied_by_agent", details)
            )

        prev_version = self.graph.topology_version
        self.graph.set_node_blocked(node_id, blocked)

        valid, reason = self.graph.validate_evacuation_invariant(
            active_positions=occupied,
            strict_all_open_nodes=self.config.strict_evacuation_invariant,
        )
        if not valid:
            # Roll back cleanly without triggering spurious topology updates.
            # Note: unblocking a node surrounded entirely by blocked obstacles
            # would otherwise create an isolated open pocket.
            self.graph.set_node_blocked(node_id, not blocked)
            self.graph.topology_version = prev_version
            return self._record(
                DynamicEvent(
                    tick,
                    event_type,
                    node_id,
                    False,
                    f"evacuation_invariant_violation:{reason}",
                    details,
                )
            )

        self._cooldown_until[node_id] = tick + self.config.toggle_cooldown
        return self._record(DynamicEvent(tick, event_type, node_id, True, "ok", details))

    def _apply_charging_change(
        self,
        tick: int,
        event_type: EventType,
        node_id: str,
        available: bool,
        details: dict[str, Any],
    ) -> DynamicEvent:
        if not self.graph.has_node(node_id):
            return self._record(
                DynamicEvent(tick, event_type, node_id, False, "unknown_node", details)
            )
        node = self.graph.get_node(node_id)
        if node.node_type != NodeType.CHARGING_STATION:
            return self._record(
                DynamicEvent(tick, event_type, node_id, False, "not_charging_station", details)
            )
        if node.is_available == available:
            return self._record(
                DynamicEvent(tick, event_type, node_id, False, "no_state_change", details)
            )
        if not available:
            current_avail = len(self.graph.charging_stations(only_available=True))
            if current_avail - 1 < self.config.min_available_charging_stations:
                return self._record(
                    DynamicEvent(
                        tick,
                        event_type,
                        node_id,
                        False,
                        "min_available_charging_stations_reached",
                        details,
                    )
                )

        self.graph.set_charging_available(node_id, available)
        self._cooldown_until[node_id] = tick + self.config.toggle_cooldown
        return self._record(DynamicEvent(tick, event_type, node_id, True, "ok", details))

    def _apply_edge_block_change(
        self,
        tick: int,
        event_type: EventType,
        edge_key: str,
        blocked: bool,
        occupied: set[str],
        details: dict[str, Any],
    ) -> DynamicEvent:
        parsed = self._parse_edge_key(edge_key)
        if parsed is None:
            return self._record(
                DynamicEvent(tick, event_type, edge_key, False, "invalid_edge_key", details)
            )
        u, v = parsed
        edge = self.graph.get_edge(u, v)
        if edge is None:
            return self._record(
                DynamicEvent(tick, event_type, edge_key, False, "unknown_edge", details)
            )
        if edge.is_blocked == blocked:
            return self._record(
                DynamicEvent(tick, event_type, edge_key, False, "no_state_change", details)
            )

        prev_version = self.graph.topology_version
        self.graph.set_edge_blocked(u, v, blocked, bidirectional=True)

        if blocked:
            valid, reason = self.graph.validate_evacuation_invariant(
                active_positions=occupied,
                strict_all_open_nodes=self.config.strict_evacuation_invariant,
            )
            if not valid:
                self.graph.set_edge_blocked(u, v, False, bidirectional=True)
                self.graph.topology_version = prev_version
                return self._record(
                    DynamicEvent(
                        tick,
                        event_type,
                        edge_key,
                        False,
                        f"evacuation_invariant_violation:{reason}",
                        details,
                    )
                )

        self._cooldown_until[self._edge_key(u, v)] = tick + self.config.toggle_cooldown
        return self._record(DynamicEvent(tick, event_type, edge_key, True, "ok", details))

    def _apply_edge_cost_change(
        self,
        tick: int,
        event_type: EventType,
        edge_key: str,
        multiplier: float,
        details: dict[str, Any],
    ) -> DynamicEvent:
        parsed = self._parse_edge_key(edge_key)
        if parsed is None:
            return self._record(
                DynamicEvent(tick, event_type, edge_key, False, "invalid_edge_key", details)
            )
        u, v = parsed
        edge = self.graph.get_edge(u, v)
        if edge is None:
            return self._record(
                DynamicEvent(tick, event_type, edge_key, False, "unknown_edge", details)
            )

        changed = self.graph.set_edge_cost_multiplier(u, v, multiplier, bidirectional=True)
        if not changed:
            return self._record(
                DynamicEvent(tick, event_type, edge_key, False, "no_state_change", details)
            )

        self._cooldown_until[self._edge_key(u, v)] = tick + self.config.toggle_cooldown
        details_out = dict(details)
        details_out["multiplier"] = multiplier
        return self._record(DynamicEvent(tick, event_type, edge_key, True, "ok", details_out))

    def _apply_intruder_spawn(
        self,
        tick: int,
        spawn_node_id: str,
        details: dict[str, Any],
    ) -> DynamicEvent:
        if not self.graph.has_node(spawn_node_id):
            return self._record(
                DynamicEvent(
                    tick, EventType.NEW_INTRUDER_SPAWN, spawn_node_id, False, "unknown_node", details
                )
            )
        node = self.graph.get_node(spawn_node_id)
        if not node.is_traversable:
            return self._record(
                DynamicEvent(
                    tick,
                    EventType.NEW_INTRUDER_SPAWN,
                    spawn_node_id,
                    False,
                    "blocked_spawn_node",
                    details,
                )
            )
        self._dynamic_intruders_spawned += 1
        self._last_intruder_spawn_tick = tick
        return self._record(
            DynamicEvent(tick, EventType.NEW_INTRUDER_SPAWN, spawn_node_id, True, "ok", details)
        )

    def _record(self, event: DynamicEvent) -> DynamicEvent:
        self.event_log.append(event)
        return event

    @staticmethod
    def _edge_key(u: str, v: str) -> str:
        a, b = (u, v) if u <= v else (v, u)
        return f"{a}<->{b}"

    @staticmethod
    def _parse_edge_key(edge_key: str) -> tuple[str, str] | None:
        if "<->" in edge_key:
            parts = edge_key.split("<->", 1)
            return parts[0], parts[1]
        if "->" in edge_key:
            parts = edge_key.split("->", 1)
            return parts[0], parts[1]
        return None

    # ------------------------------------------------------------------
    # Reporting & statistics
    # ------------------------------------------------------------------

    def get_events_at_tick(self, tick: int, only_applied: bool = False) -> list[DynamicEvent]:
        return [
            ev
            for ev in self.event_log
            if ev.tick == tick and (not only_applied or ev.applied)
        ]

    def summary_stats(self) -> dict[str, Any]:
        applied = [ev for ev in self.event_log if ev.applied]
        rejected = [ev for ev in self.event_log if not ev.applied]
        return {
            "total_attempted": len(self.event_log),
            "total_applied": len(applied),
            "total_rejected": len(rejected),
            "applied_by_type": dict(Counter(ev.event_type.value for ev in applied)),
            "rejected_by_reason": dict(Counter(ev.reason for ev in rejected)),
            "dynamic_intruders_spawned": self._dynamic_intruders_spawned,
            "topology_version": self.graph.topology_version,
        }
