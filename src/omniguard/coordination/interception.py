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
from functools import cache
import math
import random

from ..simulation.metrics import ENERGY_COST_PER_UNIT
from .local_search import OPTIMIZERS


@dataclass
class CooperativeInterception:
    optimizer: str = "tabu"
    assumed_speed: float = 1.2  # guess of the intruder speed
    stay_bonus: float = 0.1  # avoids switching targets back and forth
    discount: float = 40.0  # how much later interceptions are worth less
    cost_weight: float = 0.01  # importance of the operating cost

    def __call__(self, sim) -> dict[str, str]:
        if not sim.last_known:  # nothing to intercept: keep sensing
            return self._patrol(sim)
        drones = [d for d in sim.drones if not d.stranded]
        routes = [self._predict(sim, node) for node in sim.last_known.values()]
        options = self._options(routes)

        # Per drone and option; what is out of reach costs more than anything else.
        estimates = [[self._arrival(sim, d, option) for option in options] for d in drones]
        reachable = [cost for row in estimates for _, cost in row if cost < math.inf]
        limit = max(reachable, default=0.0) + 1.0
        costs = [[min(cost, limit) for _, cost in row] for row in estimates]
        chances = [  # per route, drone and option
            [
                [self._chance(eta, route.get(option)) for option, (eta, _) in zip(options, row)]
                for row in estimates
            ]
            for route in routes
        ]
        previous = [sim.goals.get(d.id) for d in drones]

        @cache
        def score(solution: tuple[int, ...]) -> float:
            """Expected captures, plus a bonus for keeping targets, minus the operating cost."""
            chosen = list(enumerate(solution))
            captures = sum(
                1.0 - math.prod(1.0 - chance[i][j] for i, j in chosen) for chance in chances
            )
            stay = sum(self.stay_bonus for i, j in chosen if options[j] == previous[i])
            return captures + stay - self.cost_weight * sum(costs[i][j] for i, j in chosen)

        # Start: previous target if still an option, else the nearest option.
        start = tuple(
            options.index(target) if target in options
            else min(range(len(options)), key=lambda j: row[j][0])
            for target, row in zip(previous, estimates)
        )
        rng = random.Random(f"{sim.scenario.seed}:{sim.tick}")
        best = OPTIMIZERS[self.optimizer](score, start, len(options), rng)
        return {d.id: options[j] for d, j in zip(drones, best)}

    def _patrol(self, sim) -> dict[str, str]:
        """Visit assets to detect intruders, each drone a different one."""
        assets = [n.id for n in sim.graph.assets(only_uncollected=True)]
        goals: dict[str, str] = {}
        if not assets:
            return goals
        for drone in sim.drones:
            current = sim.patrol.get(drone.id)
            taken = goals.values()
            if current not in assets or current == drone.node or current in taken:
                free = [a for a in assets if a not in taken and a != drone.node]
                current = sim.rng.choice(free or assets)
            goals[drone.id] = sim.patrol[drone.id] = current
        return goals

    def _predict(self, sim, start: str) -> dict[str, float]:
        """Expected route of an intruder: {node: ticks until it gets there}."""
        value = {n.id: n.asset.value for n in sim.graph.assets(only_uncollected=True)}
        exits = [n.id for n in sim.graph.exits()]
        node, clock, times = start, 0.0, {start: 0.0}
        for goals, merit in (
            (value, lambda route: value[route.path[-1]] / (1.0 + route.cost)),
            (exits, lambda route: -route.cost),
        ):
            if not goals:
                continue
            routes = [route for goal in goals if (route := sim.route(node, [goal])).found]
            if not routes:
                break
            path = max(routes, key=merit).path
            for a, b in zip(path, path[1:]):
                clock += sim.graph.get_edge(a, b).effective_cost / self.assumed_speed
                times.setdefault(b, clock)
            node = path[-1]
        return times

    @staticmethod
    def _options(routes: list[dict[str, float]]) -> list[str]:
        """About eight points along each route, always with its start and its end."""
        options = []
        for route in routes:
            points = list(route)
            options += [*points[:: max(1, len(points) // 8)], points[-1]]
        return list(dict.fromkeys(options))  # without repetitions

    def _arrival(self, sim, drone, target: str) -> tuple[float, float]:
        """Return (ticks to arrive, operating cost); inf if out of reach."""
        start, pending = drone.node, 0.0
        if drone.next_node is not None:  # it has to finish the current corridor first
            start, pending = drone.next_node, (1.0 - drone.progress) * drone.edge_cost
        distance = pending + sim.route(start, [target]).cost
        energy = distance * drone.kind.energy_per_unit
        if energy > 0.8 * drone.battery:
            return math.inf, math.inf
        eta = distance / drone.kind.speed
        return eta, eta * drone.kind.cost_per_tick + energy * ENERGY_COST_PER_UNIT

    def _chance(self, eta: float, when: float | None) -> float:
        """Chance of stopping an intruder expected `when`, for a drone that arrives in `eta`."""
        if when is None:  # not on the route of this intruder
            return 0.0
        if when == 0.0:  # pursuit: go where it was last seen
            return 1.0 / (1.0 + eta / 5.0)
        late = max(0.0, eta - when)  # interception: useless if the drone is late
        return math.exp(-late / 3.0) / (1.0 + when / self.discount)
