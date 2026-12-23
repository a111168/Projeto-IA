"""Core data models for the dynamic building environment (Part 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any


class NodeType(str, Enum):
    """Types of locations represented as nodes in the building graph."""

    CORRIDOR = "corridor"
    DOOR = "door"
    BARRIER = "barrier"
    ASSET = "asset"
    CHARGING_STATION = "charging_station"
    EXIT = "exit"
    DRONE_BASE = "drone_base"


class EventType(str, Enum):
    """Types of dynamic environment events occurring during simulation."""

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
    """Predefined scenario difficulty levels."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXTREME = "extreme"


class AssetDistribution(str, Enum):
    """Spatial distribution patterns for valuable assets."""

    SPREAD = "spread"
    CLUSTERED = "clustered"
    CORE = "core"


@dataclass
class Asset:
    """A high-value asset located at an ASSET node."""

    asset_id: str
    name: str
    value: float
    weight: float = 1.0
    collected: bool = False
    collected_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "value": self.value,
            "weight": self.weight,
            "collected": self.collected,
            "collected_by": self.collected_by,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Asset:
        return cls(
            asset_id=data["asset_id"],
            name=data["name"],
            value=float(data["value"]),
            weight=float(data.get("weight", 1.0)),
            collected=bool(data.get("collected", False)),
            collected_by=data.get("collected_by"),
        )


@dataclass
class Node:
    """A location in the building graph."""

    id: str
    node_type: NodeType
    pos: tuple[float, float]
    zone: str = "Z0"
    is_blocked: bool = False
    is_available: bool = True
    asset: Asset | None = None
    charge_rate: float = 0.0
    charge_capacity: int = 1
    dynamic_volatility: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.node_type == NodeType.CHARGING_STATION and self.charge_rate <= 0.0:
            self.charge_rate = 20.0
        if not 0.0 <= self.dynamic_volatility <= 1.0:
            raise ValueError(
                f"dynamic_volatility must be in [0, 1], got {self.dynamic_volatility}"
            )

    @property
    def is_traversable(self) -> bool:
        """Whether agents can currently enter or traverse this node."""
        return not self.is_blocked

    @property
    def can_recharge(self) -> bool:
        """Whether a drone can currently recharge at this node."""
        return (
            self.node_type == NodeType.CHARGING_STATION
            and self.is_available
            and not self.is_blocked
        )

    @property
    def has_uncollected_asset(self) -> bool:
        """Whether this node holds an uncollected valuable asset."""
        return self.asset is not None and not self.asset.collected

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "node_type": self.node_type.value,
            "pos": [self.pos[0], self.pos[1]],
            "zone": self.zone,
            "is_blocked": self.is_blocked,
            "is_available": self.is_available,
            "asset": self.asset.to_dict() if self.asset is not None else None,
            "charge_rate": self.charge_rate,
            "charge_capacity": self.charge_capacity,
            "dynamic_volatility": self.dynamic_volatility,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Node:
        asset_data = data.get("asset")
        return cls(
            id=data["id"],
            node_type=NodeType(data["node_type"]),
            pos=(float(data["pos"][0]), float(data["pos"][1])),
            zone=data.get("zone", "Z0"),
            is_blocked=bool(data.get("is_blocked", False)),
            is_available=bool(data.get("is_available", True)),
            asset=Asset.from_dict(asset_data) if asset_data is not None else None,
            charge_rate=float(data.get("charge_rate", 0.0)),
            charge_capacity=int(data.get("charge_capacity", 1)),
            dynamic_volatility=float(data.get("dynamic_volatility", 0.0)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class Edge:
    """A traversable connection between two nodes with an associated cost."""

    source: str
    target: str
    base_cost: float
    cost_multiplier: float = 1.0
    is_blocked: bool = False
    risk_level: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.base_cost <= 0.0:
            raise ValueError(f"Edge base_cost must be positive, got {self.base_cost}")
        if self.cost_multiplier <= 0.0:
            raise ValueError(
                f"Edge cost_multiplier must be positive, got {self.cost_multiplier}"
            )
        if not 0.0 <= self.risk_level <= 1.0:
            raise ValueError(f"Edge risk_level must be in [0, 1], got {self.risk_level}")

    @property
    def effective_cost(self) -> float:
        """Current traversal cost of this edge (inf if blocked)."""
        if self.is_blocked:
            return math.inf
        return self.base_cost * self.cost_multiplier

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "base_cost": self.base_cost,
            "cost_multiplier": self.cost_multiplier,
            "is_blocked": self.is_blocked,
            "risk_level": self.risk_level,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Edge:
        return cls(
            source=data["source"],
            target=data["target"],
            base_cost=float(data["base_cost"]),
            cost_multiplier=float(data.get("cost_multiplier", 1.0)),
            is_blocked=bool(data.get("is_blocked", False)),
            risk_level=float(data.get("risk_level", 0.0)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class DynamicEvent:
    """Record of a dynamic event attempted or applied at a given simulation tick."""

    tick: int
    event_type: EventType
    target_id: str
    applied: bool = True
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "event_type": self.event_type.value,
            "target_id": self.target_id,
            "applied": self.applied,
            "reason": self.reason,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DynamicEvent:
        return cls(
            tick=int(data["tick"]),
            event_type=EventType(data["event_type"]),
            target_id=data["target_id"],
            applied=bool(data.get("applied", True)),
            reason=data.get("reason", ""),
            details=dict(data.get("details", {})),
        )
