"""Discrete-time simulation of one mission.

Each tick: the building changes, the strategy picks the drone goals, then all
agents move in small sub-steps so that two of them cannot jump over each other.
"""

from __future__ import annotations

from collections.abc import Callable
import random

from ..agents import DRONE_TYPES, PROFILES, Drone, Intruder, gap
from ..environment import EventType, Scenario
from ..search import SearchProblem, SearchResult, astar, manhattan
from .metrics import ENERGY_COST_PER_UNIT, Metrics
from .strategies import direct_pursuit

SUBSTEPS = 10
CAPTURE_GAP = 0.25
BATTERY_MARGIN = 1.3


def default_search(problem: SearchProblem) -> SearchResult:
    return astar(problem, manhattan)


class Simulation:
    def __init__(
        self,
        scenario: Scenario,
        strategy=direct_pursuit,
        search: Callable[[SearchProblem], SearchResult] = default_search,
        drone_types: tuple[str, ...] = ("scout", "heavy"),
    ) -> None:
        self.scenario = scenario.clone()  # never change the caller's scenario
        self.graph = self.scenario.graph
        self.manager = self.scenario.create_dynamic_manager()
        self.strategy, self.search = strategy, search
        self.rng = random.Random(scenario.seed)
        self.tick = self.nodes_expanded = self.searches = 0
        self.operational_cost = 0.0
        self.capture_times: list[int] = []
        self.last_known: dict[str, str] = {}  # intruder id -> node
        self.patrol: dict[str, str] = {}  # drone id -> asset it is visiting
        self.goals: dict[str, str] = {}  # drone id -> node chosen by the strategy

        bases = [n.id for n in self.graph.drone_bases()]
        self.drones = [
            Drone(f"D{i + 1}", bases[i % len(bases)], kind=DRONE_TYPES[name])
            for i, name in enumerate(drone_types)
        ]
        self.intruders: list[Intruder] = []
        exits = [n.id for n in self.graph.exits()]
        for profile in scenario.dynamics.intruder_profiles:
            self._add_intruder(self.rng.choice(exits), profile)

    def _add_intruder(self, node: str, profile: str) -> None:
        name = f"I{len(self.intruders) + 1}"
        self.intruders.append(Intruder(name, node, profile=PROFILES[profile], entered=self.tick))

    def active(self) -> list[Intruder]:
        return [i for i in self.intruders if i.status == "active"]

    # -- main loop ------------------------------------------------------

    def run(self, max_ticks: int = 200) -> Metrics:
        """Run until every intruder, present or still to come, is out of the building."""
        spawns = [
            event.tick for event in self.scenario.scheduled_events
            if event.event_type == EventType.NEW_INTRUDER_SPAWN
        ]
        last_spawn = max(spawns, default=0)
        while self.tick < max_ticks and (self.active() or self.tick < last_spawn):
            self.step()
        return self.metrics()

    def step(self) -> None:
        self.tick += 1
        occupied = [node for agent in (*self.drones, *self.active()) for node in agent.occupied()]
        for event in self.manager.step(self.tick, occupied):
            if event.applied and event.event_type == EventType.NEW_INTRUDER_SPAWN:
                self._add_intruder(event.target_id, event.profile)
        self._detect()
        self.goals = self.strategy(self)
        for drone in self.drones:
            self.operational_cost += drone.kind.cost_per_tick
            self._recharge(drone)

        speeds = {intruder.id: intruder.speed for intruder in self.active()}
        for _ in range(SUBSTEPS):
            self._capture()
            for drone in self.drones:
                self._move_drone(drone, drone.kind.speed / SUBSTEPS)
            for intruder in self.active():
                self._move_intruder(intruder, speeds[intruder.id] / SUBSTEPS)
        self._capture()

    # -- sensing and capture --------------------------------------------

    def _detect(self) -> None:
        for intruder in self.active():
            if any(
                self.graph.manhattan_distance(d.node, intruder.node) <= d.kind.sensor_range
                for d in self.drones if not d.stranded
            ):
                self.last_known[intruder.id] = intruder.node
        # Forget the positions that a drone has reached without finding anyone.
        intruder_nodes = {i.node for i in self.active()}
        drone_nodes = {d.node for d in self.drones}
        for key, node in list(self.last_known.items()):
            if node in drone_nodes and node not in intruder_nodes:
                del self.last_known[key]

    def _capture(self) -> None:
        for intruder in self.active():
            if any(not d.stranded and gap(d, intruder) <= CAPTURE_GAP for d in self.drones):
                self.capture_times.append(self.tick - intruder.entered)
                self._remove(intruder, "captured")

    def _remove(self, intruder: Intruder, status: str) -> None:
        intruder.status = status
        self.last_known.pop(intruder.id, None)

    # -- drones ---------------------------------------------------------

    def route(self, start: str, goals) -> SearchResult:
        """Search a route for a drone, counting the effort."""
        result = self.search(SearchProblem(self.graph, start, goals))
        self.nodes_expanded += result.expanded
        self.searches += 1
        return result

    def _recharge(self, drone: Drone) -> None:
        """Charge on a free station: starts below 90% of battery and goes on until full."""
        node = self.graph.get_node(drone.node)
        others = sum(d.charging and d.node == drone.node for d in self.drones if d is not drone)
        target = drone.kind.battery if drone.charging else 0.9 * drone.kind.battery
        drone.charging = (
            drone.next_node is None
            and node.can_recharge
            and others < node.charge_capacity
            and drone.battery < target
        )
        if drone.charging:
            drone.battery = min(drone.kind.battery, drone.battery + node.charge_rate)

    def _can_recharge_from(self, drone: Drone, node: str, cost: float, stations) -> bool:
        """Whether the battery covers `cost` plus the way from `node` to a station.

        Uses the second nearest station, if any: the nearest may be switched off.
        """
        back = self.route(node, stations)
        if not back.found:
            return False
        second = self.route(node, [s for s in stations if s != back.path[-1]])
        distance = cost + (second if second.found else back).cost
        return drone.battery > distance * drone.kind.energy_per_unit * BATTERY_MARGIN

    def _drone_next(self, drone: Drone) -> str | None:
        """Next node towards the goal, or to a station if the battery is too low for that."""
        stations = [n.id for n in self.graph.charging_stations(only_available=True)]
        goal = self.goals.get(drone.id)
        if goal == drone.node and self._can_recharge_from(drone, drone.node, 0.0, stations):
            return None  # already in position: hold it
        step = self.route(drone.node, [goal]).next_node if goal else None
        if step is not None:
            cost = self.graph.get_edge(drone.node, step).effective_cost
            if self._can_recharge_from(drone, step, cost, stations):
                return step
        return self.route(drone.node, stations).next_node

    def _move_drone(self, drone: Drone, budget: float) -> None:
        budget, drone.leftover = budget + drone.leftover, 0.0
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

    # -- intruders ------------------------------------------------------

    def _move_intruder(self, intruder: Intruder, budget: float) -> None:
        budget, intruder.leftover = budget + intruder.leftover, 0.0
        if intruder.next_node is None:
            if self._try_escape(intruder):
                return
            step = intruder.next_step(self.graph, self.drones)
            if step is None:
                return
            intruder.depart(self.graph, step)
        intruder.advance(budget)
        if intruder.next_node is None:
            self._steal(intruder)
            self._try_escape(intruder)

    def _steal(self, intruder: Intruder) -> None:
        node = self.graph.get_node(intruder.node)
        if node.has_uncollected_asset and not intruder.fleeing(self.graph):
            node.asset.collected_by = intruder.id
            intruder.loot.append(node.asset)
            self.last_known[intruder.id] = node.id  # the theft triggers an alarm

    def _try_escape(self, intruder: Intruder) -> bool:
        at_exit = intruder.node in {n.id for n in self.graph.exits()}
        if at_exit and intruder.fleeing(self.graph):
            self._remove(intruder, "escaped")
        return intruder.status == "escaped"

    # -- results --------------------------------------------------------

    def metrics(self) -> Metrics:
        times = self.capture_times
        energy = sum(d.energy_used for d in self.drones)
        escaped = [i for i in self.intruders if i.status == "escaped"]
        return Metrics(
            ticks=self.tick,
            num_intruders=len(self.intruders),
            captured=len(times),
            escaped=len(escaped),
            mean_capture_time=sum(times) / len(times) if times else None,
            stolen_value=sum(asset.value for i in escaped for asset in i.loot),
            operational_cost=self.operational_cost + ENERGY_COST_PER_UNIT * energy,
            energy_used=energy,
            stranded_drones=sum(d.stranded for d in self.drones),
            nodes_expanded=self.nodes_expanded,
            searches=self.searches,
        )
