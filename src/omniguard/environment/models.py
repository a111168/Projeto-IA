"""Data models of the building: nodes, edges, assets and events."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class NodeType(str, Enum):
    CORRIDOR = "corridor"
    DOOR = "door"
    BARRIER = "barrier"
    ASSET = "asset"
    CHARGING_STATION = "charging_station"
    EXIT = "exit"
    DRONE_BASE = "drone_base"


class EventType(str, Enum):
    DOOR_CLOSED = "door_closed"
    DOOR_OPENED = "door_opened"
    BARRIER_ACTIVATED = "barrier_activated"
    BARRIER_DEACTIVATED = "barrier_deactivated"
    CHARGING_STATION_DISABLED = "charging_station_disabled"
    CHARGING_STATION_ENABLED = "charging_station_enabled"
    EDGE_CONGESTED = "edge_congested"
    EDGE_CLEARED = "edge_cleared"
    EDGE_BLOCKED = "edge_blocked"
    EDGE_UNBLOCKED = "edge_unblocked"
    NEW_INTRUDER_SPAWN = "new_intruder_spawn"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXTREME = "extreme"


class AssetDistribution(str, Enum):
    SPREAD = "spread"
    CLUSTERED = "clustered"
    CORE = "core"


@dataclass
class Asset:
    value: float
    weight: float = 1.0  # slows down the intruder who carries it
    collected_by: str | None = None  # intruder id, once stolen


@dataclass
class Node:
    id: str
    node_type: NodeType
    pos: tuple[float, float]
    zone: str = ""
    is_blocked: bool = False  # closed door or active barrier
    dynamic_volatility: float = 0.0  # how easily a door or barrier toggles, in [0, 1]
    asset: Asset | None = None
    is_available: bool = True  # charging stations may be switched off
    charge_rate: float = 20.0  # battery units per tick
    charge_capacity: int = 1  # drones charging at the same time

    @property
    def can_recharge(self) -> bool:
        return self.node_type == NodeType.CHARGING_STATION and self.is_available

    @property
    def has_uncollected_asset(self) -> bool:
        return self.asset is not None and self.asset.collected_by is None


@dataclass
class Edge:
    """Two-way corridor: the same object serves both directions."""

    source: str
    target: str
    base_cost: float = 1.0
    risk_level: float = 0.0  # risky corridors are congested or blocked more often
    cost_multiplier: float = 1.0  # above 1 while congested
    is_blocked: bool = False

    @property
    def id(self) -> str:
        return "<->".join(sorted((self.source, self.target)))

    @property
    def effective_cost(self) -> float:
        return math.inf if self.is_blocked else self.base_cost * self.cost_multiplier


@dataclass(frozen=True)
class DynamicEvent:
    """A change of the building, scheduled or already attempted."""

    tick: int
    event_type: EventType
    target_id: str  # node id, or edge id ("u<->v")
    profile: str | None = None  # of the new intruder, for spawns
    applied: bool = True
    reason: str = "ok"  # why it was rejected, if it was
