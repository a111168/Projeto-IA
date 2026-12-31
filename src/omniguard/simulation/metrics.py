"""Results of one simulation run."""

from __future__ import annotations

from dataclasses import dataclass

ENERGY_COST_PER_UNIT = 0.1


@dataclass
class Metrics:
    ticks: int
    num_intruders: int
    captured: int
    escaped: int
    mean_capture_time: float | None  # ticks from entry; None if no capture
    stolen_value: float  # carried out by intruders who escaped
    operational_cost: float
    energy_used: float
    stranded_drones: int
    nodes_expanded: int  # by the drones only: intruders always use A*
    searches: int  # route searches made by the drones
