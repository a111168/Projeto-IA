"""Random and scheduled changes of the building during a mission."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
import random

from .graph import BuildingGraph
from .models import DynamicEvent, Edge, EventType, Node

# What each event changes in its node or corridor: field and new value.
CHANGES = {
    EventType.DOOR_CLOSED: ("is_blocked", True),
    EventType.DOOR_OPENED: ("is_blocked", False),
    EventType.BARRIER_ACTIVATED: ("is_blocked", True),
    EventType.BARRIER_DEACTIVATED: ("is_blocked", False),
    EventType.EDGE_BLOCKED: ("is_blocked", True),
    EventType.EDGE_UNBLOCKED: ("is_blocked", False),
    EventType.CHARGING_STATION_DISABLED: ("is_available", False),
    EventType.CHARGING_STATION_ENABLED: ("is_available", True),
    EventType.EDGE_CONGESTED: ("cost_multiplier", None),  # value set in the configuration
    EventType.EDGE_CLEARED: ("cost_multiplier", 1.0),
}


@dataclass(frozen=True)
class DynamicConfig:
    """How often things change. Probabilities are per tick."""

    door_toggle_prob: float = 0.08
    barrier_toggle_prob: float = 0.06
    charging_outage_prob: float = 0.03
    charging_recovery_prob: float = 0.25
    edge_congestion_prob: float = 0.20
    edge_clear_prob: float = 0.25
    edge_block_prob: float = 0.08
    edge_unblock_prob: float = 0.30
    new_intruder_spawn_prob: float = 0.05
    congestion_multiplier: float = 2.0
    max_events_per_tick: int = 4
    toggle_cooldown: int = 3  # ticks before the same thing can change again
    min_available_charging_stations: int = 1
    max_dynamic_intruders: int = 2
    intruder_spawn_cooldown: int = 12
    intruder_profiles: tuple[str, ...] = ("opportunist", "evasive")  # of all the intruders

    def without_random_events(self) -> DynamicConfig:
        return replace(self, **{f.name: 0.0 for f in fields(self) if f.name.endswith("_prob")})


class DynamicEnvironmentManager:
    """Applies the events, but never leaves anybody without a way out.

    Every attempt, applied or rejected, is kept in `event_log`.
    """

    def __init__(
        self,
        graph: BuildingGraph,
        config: DynamicConfig = DynamicConfig(),
        seed: int | None = None,
        scheduled_events: Iterable[DynamicEvent] = (),
    ) -> None:
        self.graph, self.config = graph, config
        self.scheduled_events = list(scheduled_events)
        self.event_log: list[DynamicEvent] = []
        self._rng = random.Random(seed)
        self._cooldown_until: dict[str, int] = {}
        self._changes_left = 0  # random changes still allowed in this tick
        self._spawned = 0
        self._last_spawn = -10**9

    def step(self, tick: int, active_positions: Iterable[str] = ()) -> list[DynamicEvent]:
        """Run one tick and return its events. Nodes in `active_positions` never close."""
        occupied = set(active_positions)
        first = len(self.event_log)
        for event in self.scheduled_events:
            if event.tick == tick:
                self.apply_event(tick, event.event_type, event.target_id, occupied, event.profile)
        self._changes_left = self.config.max_events_per_tick
        self._change_nodes(tick, occupied)
        self._change_corridors(tick, occupied)
        self._spawn_intruder(tick)
        return self.event_log[first:]

    def apply_event(
        self,
        tick: int,
        event_type: EventType,
        target_id: str,
        active_positions: Iterable[str] = (),
        profile: str | None = None,
    ) -> DynamicEvent:
        """Attempt one event and record the outcome."""
        if event_type == EventType.NEW_INTRUDER_SPAWN:  # the simulation creates the intruder
            self._spawned += 1
            self._last_spawn = tick
            reason = "ok"
        else:
            reason = self._change(event_type, target_id, active_positions)
            if reason == "ok":
                self._cooldown_until[target_id] = tick + self.config.toggle_cooldown
        event = DynamicEvent(tick, event_type, target_id, profile, reason == "ok", reason)
        self.event_log.append(event)
        return event

    def _change(self, event_type: EventType, target_id: str, occupied: Iterable[str]) -> str:
        """Change the building; return "ok" or the reason for leaving it as it was."""
        graph = self.graph
        is_edge = "<->" in target_id
        item = graph.get_edge(*target_id.split("<->")) if is_edge else graph.get_node(target_id)
        field, new = CHANGES[event_type]
        if event_type == EventType.EDGE_CONGESTED:
            new = self.config.congestion_multiplier
        old = getattr(item, field)

        if new == old:
            return "no_state_change"
        if event_type == EventType.CHARGING_STATION_DISABLED:
            available = len(graph.charging_stations(only_available=True))
            if available <= self.config.min_available_charging_stations:
                return "min_available_charging_stations_reached"
        if field == "is_blocked" and new and target_id in occupied:
            return "occupied_by_agent"

        setattr(item, field, new)
        if field == "is_blocked" and not graph.evacuation_ok(occupied):
            setattr(item, field, old)
            return "evacuation_invariant_violation"
        return "ok"

    # -- random events --------------------------------------------------

    def _ready(self, tick: int, items: list) -> list[Node | Edge]:
        """The items that may change in this tick, in random order."""
        self._rng.shuffle(items)
        return [i for i in items if tick >= self._cooldown_until.get(i.id, 0)]

    def _attempt(
        self, prob: float, tick: int, event_type: EventType, target_id: str, occupied: set[str]
    ) -> None:
        """Attempt an event with probability `prob`, if the tick still allows more changes."""
        if self._changes_left > 0 and self._rng.random() < prob:
            event = self.apply_event(tick, event_type, target_id, occupied)
            self._changes_left -= event.applied

    def _change_nodes(self, tick: int, occupied: set[str]) -> None:
        cfg, graph = self.config, self.graph
        for door in self._ready(tick, graph.doors()):
            event_type = EventType.DOOR_OPENED if door.is_blocked else EventType.DOOR_CLOSED
            prob = cfg.door_toggle_prob * (0.5 + door.dynamic_volatility)
            self._attempt(prob, tick, event_type, door.id, occupied)

        for barrier in self._ready(tick, graph.barriers()):
            event_type = (
                EventType.BARRIER_DEACTIVATED if barrier.is_blocked else EventType.BARRIER_ACTIVATED
            )
            prob = cfg.barrier_toggle_prob * (0.5 + barrier.dynamic_volatility)
            self._attempt(prob, tick, event_type, barrier.id, occupied)

        for station in self._ready(tick, graph.charging_stations()):
            if station.is_available:
                prob, event_type = cfg.charging_outage_prob, EventType.CHARGING_STATION_DISABLED
            else:
                prob, event_type = cfg.charging_recovery_prob, EventType.CHARGING_STATION_ENABLED
            self._attempt(prob, tick, event_type, station.id, occupied)

    def _change_corridors(self, tick: int, occupied: set[str]) -> None:
        cfg, rng = self.config, self._rng
        normal = []
        for edge in self._ready(tick, self.graph.all_edges()):
            if edge.is_blocked:
                prob, event_type = cfg.edge_unblock_prob, EventType.EDGE_UNBLOCKED
            elif edge.cost_multiplier > 1.0:
                prob, event_type = cfg.edge_clear_prob, EventType.EDGE_CLEARED
            else:
                normal.append(edge)
                continue
            self._attempt(prob, tick, event_type, edge.id, occupied)

        # At most one new congestion and one new block per tick, likelier in risky corridors.
        for prob, event_type in (
            (cfg.edge_congestion_prob, EventType.EDGE_CONGESTED),
            (cfg.edge_block_prob, EventType.EDGE_BLOCKED),
        ):
            if normal and self._changes_left > 0 and rng.random() < prob:
                edge = rng.choices(normal, weights=[0.2 + e.risk_level for e in normal])[0]
                if self.apply_event(tick, event_type, edge.id, occupied).applied:
                    self._changes_left -= 1
                    normal.remove(edge)

    def _spawn_intruder(self, tick: int) -> None:
        cfg, rng = self.config, self._rng
        if (
            self._spawned < cfg.max_dynamic_intruders
            and tick - self._last_spawn >= cfg.intruder_spawn_cooldown
            and rng.random() < cfg.new_intruder_spawn_prob
        ):
            entrance = rng.choice(self.graph.exits())
            profile = rng.choice(cfg.intruder_profiles)
            self.apply_event(tick, EventType.NEW_INTRUDER_SPAWN, entrance.id, profile=profile)
