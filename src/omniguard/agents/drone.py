"""Drones with different speed, battery and operating cost."""

from __future__ import annotations

from dataclasses import dataclass

from .base import Agent


@dataclass(frozen=True)
class DroneType:
    speed: float  # cost units per tick (keep <= 2)
    battery: float
    energy_per_unit: float  # battery spent per cost unit travelled
    cost_per_tick: float
    sensor_range: float  # Manhattan radius, ignores walls


DRONE_TYPES = {
    "scout": DroneType(
        speed=1.6, battery=80.0, energy_per_unit=2.0, cost_per_tick=1.5, sensor_range=4.0
    ),
    "heavy": DroneType(
        speed=1.2, battery=140.0, energy_per_unit=1.5, cost_per_tick=1.0, sensor_range=3.0
    ),
}


@dataclass
class Drone(Agent):
    kind: DroneType = DRONE_TYPES["scout"]
    battery: float = 0.0  # starts full
    charging: bool = False
    energy_used: float = 0.0

    def __post_init__(self) -> None:
        self.battery = self.battery or self.kind.battery

    @property
    def stranded(self) -> bool:
        return self.battery <= 1e-9
