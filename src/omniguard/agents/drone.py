"""Drones with different speed, battery and operating cost."""

from __future__ import annotations

from dataclasses import dataclass

from .base import Agent


@dataclass(frozen=True)
class DroneType:
    name: str
    speed: float  # cost units per tick (keep <= 2)
    battery: float
    energy_per_unit: float  # battery spent per cost unit travelled
    cost_per_tick: float
    sensor_range: float  # Manhattan radius, ignores walls


DRONE_TYPES = {
    "scout": DroneType("scout", 1.6, 80.0, 2.0, 1.5, 4.0),
    "heavy": DroneType("heavy", 1.2, 140.0, 1.5, 1.0, 3.0),
}


@dataclass
class Drone(Agent):
    kind: DroneType = DRONE_TYPES["scout"]
    battery: float = 0.0
    charging: bool = False
    energy_used: float = 0.0

    def __post_init__(self) -> None:
        self.battery = self.battery or self.kind.battery

    @property
    def stranded(self) -> bool:
        return self.battery <= 1e-9
