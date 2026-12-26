"""Cooperative interception, replanned every tick.

Only public information is used (last known positions, assets still in place,
exits, own drones); intruder profiles and loot are never read.

1. Predict each known intruder's route: best asset, then nearest exit.
2. Candidate targets: points of those routes (they end at an exit).
3. Choose one target per drone, jointly, with iterative improvement.
With no known intruder, the drones patrol different assets.

Scout/heavy differences enter through arrival time (speed) and reachability
(battery).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from .local_search import OPTIMIZERS


@dataclass
class CooperativeInterception:
    optimizer: str = "tabu"
    assumed_speed: float = 1.2  # guess of the intruder speed
    stay_bonus: float = 0.1  # avoids switching targets back and forth
    pursuit_weight: float = 2.0  # value of chasing the last known position
    discount: float = 40.0  # how much later interceptions are worth less

    def _predict(self, sim, start: str) -> dict[str, float]:
        """Return {node: expected tick offset at which the intruder is there}."""
        times = {start: 0.0}
        node, clock = start, 0.0
        assets = sim.graph.assets(only_uncollected=True)
        legs = [a.id for a in assets]
        exits = [n.id for n in sim.graph.exits()]
        for goals in (legs, exits):
            if not goals:
                continue
            routes = [sim.route(node, [g]) for g in goals]
            routes = [r for r in routes if r.found]
            if not routes:
                break
            if goals is legs:
                value = {a.id: a.asset.value for a in assets}
                route = max(routes, key=lambda r: value[r.path[-1]] / (1.0 + r.cost))
            else:
                route = min(routes, key=lambda r: r.cost)
            for a, b in zip(route.path, route.path[1:]):
                clock += sim.graph.get_edge(a, b).effective_cost / self.assumed_speed
                times.setdefault(b, clock)
            node = route.path[-1]
        return times

    def _arrival(self, sim, drone, target: str) -> float:
        """Ticks until the drone can be at `target`; inf if out of reach."""
        start, pending = drone.node, 0.0
        if drone.next_node is not None:
            start, pending = drone.next_node, (1.0 - drone.progress) * drone.edge_cost
        route = sim.route(start, [target])
        cost = pending + route.cost
        if cost * drone.kind.energy_per_unit > 0.8 * drone.battery:
            return math.inf
        return cost / drone.kind.speed

    def _patrol(self, sim) -> dict[str, str]:
        """Visit assets to detect intruders, each drone a different one."""
        assets = [n.id for n in sim.graph.assets(only_uncollected=True)]
        goals: dict[str, str] = {}
        for drone in sim.drones:
            current = sim.patrol.get(drone.id)
            taken = set(goals.values())
            if current not in assets or current == drone.node or current in taken:
                free = [a for a in assets if a not in taken and a != drone.node] or assets
                if not free:
                    break
                current = sim.rng.choice(free)
            goals[drone.id] = sim.patrol[drone.id] = current
        return goals

    def __call__(self, sim) -> dict[str, str]:
        if not sim.last_known:  # nothing to intercept: keep sensing
            return self._patrol(sim)
        routes = [self._predict(sim, node) for node in sim.last_known.values()]
        options: list[str] = []
        for route in routes:
            points = list(route)
            stride = max(1, len(points) // 8)
            options += [points[0], *points[::stride], points[-1]]
        options = list(dict.fromkeys(options))
        drones = [d for d in sim.drones if not d.stranded]
        if not drones:
            return {}

        arrival = [[self._arrival(sim, d, o) for o in options] for d in drones]
        # threats: (weight, probability that drone d stops it from option o)
        threats = []
        for route in routes:
            table = []
            for row in arrival:
                probs = []
                for option, eta in zip(options, row):
                    p = 0.0
                    if option in route and eta < math.inf:
                        when = route[option]
                        if when == 0.0:  # pursuit
                            p = self.pursuit_weight / (1.0 + eta / 5.0)
                        else:  # interception: useless if the drone is late
                            p = math.exp(-max(0.0, eta - when) / 3.0) / (1.0 + when / self.discount)
                    probs.append(p)
                table.append(probs)
            threats.append((1.0, table))
        previous = [sim.goals.get(d.id) for d in drones]
        cache: dict[tuple[int, ...], float] = {}

        def score(solution: tuple[int, ...]) -> float:
            if solution not in cache:
                value = sum(
                    weight * (1.0 - math.prod(1.0 - table[i][j] for i, j in enumerate(solution)))
                    for weight, table in threats
                )
                value += sum(
                    self.stay_bonus for i, j in enumerate(solution) if options[j] == previous[i]
                )
                cache[solution] = value
            return cache[solution]

        # Start: previous target if still an option, else the nearest option.
        start = tuple(
            options.index(prev) if prev in options
            else min(range(len(options)), key=lambda j: arrival[i][j])
            for i, prev in enumerate(previous)
        )
        rng = random.Random(f"{sim.scenario.seed}:{sim.tick}")
        best = OPTIMIZERS[self.optimizer](score, start, len(options), rng)
        return {d.id: options[j] for d, j in zip(drones, best)}
