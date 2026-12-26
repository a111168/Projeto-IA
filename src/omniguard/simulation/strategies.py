"""Coordination strategies: strategy(simulation) -> {drone_id: goal_node}."""

from __future__ import annotations


def direct_pursuit(sim) -> dict[str, str]:
    """Baseline, no cooperation: chase the nearest known intruder, else patrol."""
    goals: dict[str, str] = {}
    known = list(sim.last_known.values())
    assets = [n.id for n in sim.graph.assets(only_uncollected=True)]
    for i, drone in enumerate(sim.drones):
        if known:
            goals[drone.id] = min(
                known, key=lambda n: (sim.graph.manhattan_distance(drone.node, n), n)
            )
        elif assets:
            current = sim.patrol.get(drone.id)
            if current is None or current == drone.node or current not in assets:
                current = sim.rng.choice(assets)
            goals[drone.id] = sim.patrol[drone.id] = current
    return goals
