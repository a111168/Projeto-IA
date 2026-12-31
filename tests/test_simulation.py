from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.agents import DRONE_TYPES, PROFILES, Agent, gap
from omniguard.environment import (
    BuildingGraph, Difficulty, DynamicConfig, Node, NodeType, Scenario, generate_scenario,
)
from omniguard.simulation import Simulation
from omniguard.simulation.engine import BATTERY_MARGIN


def _building(nodes: dict[str, tuple[NodeType, tuple[float, float]]], *edges) -> Scenario:
    """Hand-made building with one opportunist and no random events."""
    graph = BuildingGraph()
    for name, (node_type, pos) in nodes.items():
        graph.add_node(Node(name, node_type, pos))
    for u, v in edges:
        graph.add_edge(u, v)
    config = DynamicConfig(intruder_profiles=("opportunist",)).without_random_events()
    return Scenario(seed=0, graph=graph, dynamics=config)


def _one_drone():
    scenario = generate_scenario(Difficulty.EASY, seed=1, intruder_profiles=())
    sim = Simulation(scenario, drone_types=("scout",))
    return sim, sim.drones[0]


class TestSimulation(unittest.TestCase):
    def test_gap(self) -> None:
        a = Agent("a", "u", "v", progress=0.3)
        b = Agent("b", "v", "u", progress=0.6)
        self.assertAlmostEqual(gap(a, b), 0.1)
        self.assertAlmostEqual(gap(a, Agent("c", "v")), 0.7)
        self.assertEqual(gap(a, Agent("d", "w")), float("inf"))
        self.assertEqual(gap(Agent("e", "u"), Agent("f", "u")), 0.0)

    def test_agents_move_at_their_speed(self) -> None:
        # Two corridors with 20 nodes: "a" for the drone and "b" for the intruder.
        nodes, edges = {}, []
        for row, y in (("a", 0), ("b", 9)):
            for x in range(20):
                nodes[f"{row}{x}"] = (NodeType.CORRIDOR, (x, y))
            edges += [(f"{row}{x}", f"{row}{x + 1}") for x in range(19)]
        nodes["a0"] = (NodeType.DRONE_BASE, (0, 0))
        nodes["a19"] = (NodeType.CHARGING_STATION, (19, 0))
        nodes["b19"] = (NodeType.EXIT, (19, 9))
        for kind in DRONE_TYPES:
            scenario = _building(nodes, *edges)
            sim = Simulation(scenario, lambda sim: {"D1": "a19"}, drone_types=(kind,))
            drone, intruder = sim.drones[0], sim.intruders[0]
            intruder.node = "b0"  # nothing to steal: it goes to the exit
            for _ in range(10):
                sim.step()
            for agent, speed in ((drone, drone.kind.speed), (intruder, intruder.speed)):
                distance = int(agent.node[1:]) + agent.progress + agent.leftover
                self.assertAlmostEqual(distance, 10 * speed)

    def test_capture_where_two_routes_cross(self) -> None:
        # The drone goes from w to e and the intruder from n to s, through c.
        scenario = _building(
            {"w": (NodeType.DRONE_BASE, (-1, 0)), "c": (NodeType.CORRIDOR, (0, 0)),
             "e": (NodeType.CHARGING_STATION, (1, 0)), "n": (NodeType.CORRIDOR, (0, 1)),
             "s": (NodeType.EXIT, (0, -1))},
            ("w", "c"), ("c", "e"), ("n", "c"), ("c", "s"),
        )
        sim = Simulation(scenario, lambda sim: {"D1": "e"}, drone_types=("scout",))
        sim.intruders[0].node = "n"
        sim.step()
        self.assertEqual(sim.intruders[0].status, "captured")

    def test_runs_are_reproducible_and_consistent(self) -> None:
        for difficulty in Difficulty:
            scenario = generate_scenario(difficulty, seed=4).freeze_dynamics(150)
            before = scenario.graph.clone()
            first = Simulation(scenario).run(150)
            self.assertEqual(first, Simulation(scenario).run(150))
            self.assertEqual(scenario.graph.all_nodes(), before.all_nodes())
            self.assertEqual(scenario.graph.all_edges(), before.all_edges())
            self.assertLessEqual(first.captured + first.escaped, first.num_intruders)
            self.assertGreaterEqual(first.energy_used, 0.0)

    def test_drone_does_not_leave_goal_without_reachable_charger(self) -> None:
        sim, drone = _one_drone()
        sim.goals[drone.id] = sim.graph.neighbors(drone.node)[0][0]
        for station in sim.graph.charging_stations():
            station.is_available = False
        self.assertIsNone(sim._drone_next(drone))

    def test_drone_holds_position_at_goal(self) -> None:
        sim, drone = _one_drone()
        sim.goals[drone.id] = drone.node
        self.assertIsNone(sim._drone_next(drone))
        drone.battery = 1.0  # too low to wait: go and recharge
        self.assertIsNotNone(sim._drone_next(drone))

    def test_battery_check_uses_second_nearest_station(self) -> None:
        sim, drone = _one_drone()
        stations = [n.id for n in sim.graph.charging_stations()]
        near, far = sorted(sim.route(drone.node, [s]).cost for s in stations)
        self.assertLess(near, far)

        drone.battery = (near + far) / 2 * drone.kind.energy_per_unit * BATTERY_MARGIN
        self.assertFalse(sim._can_recharge_from(drone, drone.node, 0.0, stations))

    def test_intruder_leaves_when_nothing_is_left_to_steal(self) -> None:
        scenario = generate_scenario(Difficulty.EASY, seed=1, intruder_profiles=("evasive",))
        for node in scenario.graph.assets():
            node.asset.collected_by = "someone"
        result = Simulation(scenario, lambda sim: {}).run(50)
        self.assertEqual((result.ticks, result.escaped, result.stolen_value), (1, 1, 0))

    def test_intruders_who_enter_later_have_the_chosen_profile(self) -> None:
        entered_later = 0
        for seed in range(5):
            scenario = generate_scenario(Difficulty.HARD, seed, intruder_profiles=("evasive",))
            sim = Simulation(scenario.freeze_dynamics(60), lambda sim: {})
            sim.run(60)
            entered_later += len(sim.intruders) - 1
            self.assertEqual({i.profile for i in sim.intruders}, {PROFILES["evasive"]})
        self.assertGreater(entered_later, 0)


if __name__ == "__main__":
    unittest.main()
