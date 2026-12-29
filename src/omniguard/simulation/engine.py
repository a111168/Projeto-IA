"""Discrete-time simulation of one mission.

Each tick: the building changes, strategy picks drone goals, then all agents
move in small sub-steps so that two agents cannot jump over each other.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from ..agents import DRONE_TYPES, PROFILES, Drone, Intruder
from ..agents.base import gap
from ..environment import EventType, Scenario
from ..search import SearchProblem, SearchResult, astar, manhattan
from .metrics import ENERGY_COST_PER_UNIT, Metrics
from .strategies import direct_pursuit

SUBSTEPS = 10
CAPTURE_GAP = 0.25
BATTERY_MARGIN = 1.3


class Simulation:
    def __init__(
        self,
        scenario: Scenario,
        strategy=direct_pursuit,
        heuristic=manhattan,
        drone_types: tuple[str, ...] = ("scout", "heavy"),
        intruder_profiles: tuple[str, ...] = ("opportunist", "evasive"),
        search_algorithm: Callable[[SearchProblem], SearchResult] | None = None,
    ) -> None:
        self.scenario = scenario.clone()  # never mutate the caller's scenario
        self.graph = self.scenario.graph
        self.manager = self.scenario.create_dynamic_manager()
        self.strategy, self.heuristic = strategy, heuristic
        self.search_algorithm = search_algorithm
        self.rng = random.Random(scenario.seed)
        bases = [n.id for n in self.graph.drone_bases()]
        self.drones = [
            Drone(f"D{i + 1}", bases[i % len(bases)], kind=DRONE_TYPES[name])
            for i, name in enumerate(drone_types)
        ]
        self.intruders: list[Intruder] = []
        self.entered: dict[str, int] = {}
        self.capture_times: list[int] = []
        self.last_known: dict[str, str] = {}  # intruder id -> node
        self.patrol: dict[str, str] = {}
        self.goals: dict[str, str] = {}
        self.tick = self.nodes_expanded = self.searches = 0
        self.operational_cost = 0.0
        exits = [n.id for n in self.graph.exits()]
        for name in intruder_profiles:
            self._add_intruder(self.rng.choice(exits), name)

    # -- setup ----------------------------------------------------------

    def _add_intruder(self, node: str, profile: str) -> None:
        intruder = Intruder(f"I{len(self.intruders) + 1}", node, profile=PROFILES[profile])
        self.intruders.append(intruder)
        self.entered[intruder.id] = self.tick

    def active(self) -> list[Intruder]:
        return [i for i in self.intruders if i.status == "active"]

    # -- main loop ------------------------------------------------------

    def run(self, max_ticks: int = 200) -> Metrics:
        last_spawn = max(
            (e.tick for e in self.scenario.scheduled_events
             if e.event_type == EventType.NEW_INTRUDER_SPAWN),
            default=0,
        )
        while self.tick < max_ticks and (self.active() or self.tick < last_spawn):
            self.step()
        return self.metrics()

    def step(self) -> None:
        self.tick += 1
        agents = [*self.drones, *self.active()]
        occupied = [n for a in agents for n in a.occupied()]
        for event in self.manager.step(self.tick, occupied):
            if event.applied and event.event_type == EventType.NEW_INTRUDER_SPAWN:
                self._add_intruder(event.target_id, event.details["profile"])
        self._detect()
        self.goals = self.strategy(self)
        self.operational_cost += sum(d.kind.cost_per_tick for d in self.drones)
        for drone in self.drones:
            self._recharge(drone)

        budget = {d.id: d.kind.speed / SUBSTEPS for d in self.drones}
        budget.update({i.id: i.speed / SUBSTEPS for i in self.active()})
        for _ in range(SUBSTEPS):
            self._capture()
            for drone in self.drones:
                self._move_drone(drone, budget[drone.id])
            for intruder in self.active():
                self._move_intruder(intruder, budget[intruder.id])
            self._capture()

    # -- sensing and capture -------------------------------------------

    def _detect(self) -> None:
        for intruder in self.active():
            if any(
                self.graph.manhattan_distance(d.node, intruder.node) <= d.kind.sensor_range
                for d in self.drones if not d.stranded
            ):
                self.last_known[intruder.id] = intruder.node
        # Forget positions that a drone has reached without finding anyone.
        visible = {i.node for i in self.active()}
        for key, node in list(self.last_known.items()):
            if node not in visible and any(d.node == node for d in self.drones):
                del self.last_known[key]

    def _capture(self) -> None:
        for intruder in self.active():
            if any(not d.stranded and gap(d, intruder) <= CAPTURE_GAP for d in self.drones):
                intruder.status = "captured"
                self.capture_times.append(self.tick - self.entered[intruder.id])
                self.last_known.pop(intruder.id, None)

    # -- movement -------------------------------------------------------

    def route(self, start: str, goals):
        problem = SearchProblem(self.graph, start, goals)
        result = (
            self.search_algorithm(problem)
            if self.search_algorithm is not None
            else astar(problem, self.heuristic)
        )
        self.nodes_expanded += result.expanded
        self.searches += 1
        return result

    def _recharge(self, drone: Drone) -> None:
        if drone.next_node is not None:
            drone.charging = False
            return
        node = self.graph.get_node(drone.node)
        full = drone.battery >= drone.kind.battery
        busy = sum(d.charging and d.node == drone.node for d in self.drones if d is not drone)
        low = drone.charging or drone.battery < 0.9 * drone.kind.battery
        drone.charging = node.can_recharge and not full and low and busy < node.charge_capacity
        if drone.charging:
            drone.battery = min(drone.kind.battery, drone.battery + node.charge_rate)

    def _can_recharge_from(self, drone: Drone, node: str, cost: float, stations) -> bool:
        """Whether the battery covers `cost` plus the way from `node` to a station.

        Uses the second nearest station, if any: the nearest may be switched off.
        """
        back = self.route(node, stations)
        if back.found:
            others = [s for s in stations if s != back.path[-1]]
            second = self.route(node, others)
            back = second if second.found else back
        needed = (cost + back.cost) * drone.kind.energy_per_unit * BATTERY_MARGIN
        return back.found and drone.battery > needed

    def _drone_next(self, drone: Drone) -> str | None:
        """Follow the goal only if a station stays reachable afterwards."""
        stations = [n.id for n in self.graph.charging_stations(only_available=True)]
        goal = self.goals.get(drone.id)
        if goal == drone.node and self._can_recharge_from(drone, drone.node, 0.0, stations):
            return None  # already in position: hold it
        path = self.route(drone.node, [goal]).path if goal else None
        if path and len(path) > 1:
            step = path[1]
            cost = self.graph.get_edge(drone.node, step).effective_cost
            if self._can_recharge_from(drone, step, cost, stations):
                return step
        to_station = self.route(drone.node, stations)
        path = to_station.path
        return path[1] if path and len(path) > 1 else None

    def _move_drone(self, drone: Drone, budget: float) -> None:
        if drone.charging or drone.stranded:
            return
        if drone.next_node is None:
            step = self._drone_next(drone)
            if step is None:
                return
            drone.depart(self.graph, step)
        energy = drone.kind.energy_per_unit
        used = drone.advance(min(budget, drone.battery / energy))
        drone.battery -= used * energy
        drone.energy_used += used * energy

    def _move_intruder(self, intruder: Intruder, budget: float) -> None:
        if intruder.next_node is None:
            self._try_escape(intruder)
            if intruder.status != "active":
                return
            step, _ = intruder.next_step(self.graph, self.drones)
            if step is None:
                return
            intruder.depart(self.graph, step)
        intruder.advance(budget)
        if intruder.next_node is None:
            self._arrive(intruder)

    def _arrive(self, intruder: Intruder) -> None:
        node = self.graph.get_node(intruder.node)
        if node.has_uncollected_asset and intruder.loot_count < intruder.profile.quota:
            asset = self.graph.collect_asset(node.id, intruder.id)
            intruder.loot_count += 1
            intruder.loot_value += asset.value
            intruder.loot_weight += asset.weight
            self.last_known[intruder.id] = node.id  # theft triggers an alarm
        self._try_escape(intruder)

    def _try_escape(self, intruder: Intruder) -> None:
        """Leave through an exit once the quota is met or nothing is left to steal."""
        fleeing = (
            intruder.loot_count >= intruder.profile.quota
            or not self.graph.assets(only_uncollected=True)
        )
        if fleeing and intruder.node in {n.id for n in self.graph.exits()}:
            intruder.status = "escaped"
            self.last_known.pop(intruder.id, None)

    # -- results --------------------------------------------------------

    def metrics(self) -> Metrics:
        energy = sum(d.energy_used for d in self.drones)
        times = self.capture_times
        return Metrics(
            ticks=self.tick,
            num_drones=len(self.drones),
            num_intruders=len(self.intruders),
            captured=len(times),
            escaped=sum(i.status == "escaped" for i in self.intruders),
            mean_capture_time=sum(times) / len(times) if times else None,
            stolen_value=sum(i.loot_value for i in self.intruders if i.status == "escaped"),
            operational_cost=self.operational_cost + ENERGY_COST_PER_UNIT * energy,
            energy_used=energy,
            stranded_drones=sum(d.stranded for d in self.drones),
            nodes_expanded=self.nodes_expanded,
            searches=self.searches,
        )