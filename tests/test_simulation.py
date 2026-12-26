from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.agents.base import Agent, gap
from omniguard.environment import Difficulty, ScenarioGenerator
from omniguard.simulation import Simulation


class TestSimulation(unittest.TestCase):
    def test_gap(self) -> None:
        a = Agent("a", "u", "v", progress=0.3)
        b = Agent("b", "v", "u", progress=0.6)
        self.assertAlmostEqual(gap(a, b), 0.1)
        self.assertAlmostEqual(gap(a, Agent("c", "v")), 0.7)
        self.assertEqual(gap(a, Agent("d", "w")), float("inf"))

    def test_runs_are_reproducible_and_consistent(self) -> None:
        for difficulty in Difficulty:
            scenario = ScenarioGenerator.from_difficulty(difficulty, seed=4).freeze_dynamics(150)
            before = scenario.graph.to_dict()
            first = Simulation(scenario).run(150)
            self.assertEqual(first, Simulation(scenario).run(150))
            self.assertEqual(scenario.graph.to_dict(), before)
            self.assertLessEqual(first.captured + first.escaped, first.num_intruders)
            self.assertGreaterEqual(first.energy_used, 0.0)

    def test_drone_does_not_leave_goal_without_reachable_charger(self) -> None:
        scenario = ScenarioGenerator.from_difficulty(Difficulty.EASY, seed=1)
        sim = Simulation(scenario, drone_types=("scout",), intruder_profiles=())
        drone = sim.drones[0]
        sim.goals[drone.id] = sim.graph.neighbors(drone.node)[0][0]
        for station in sim.graph.charging_stations(only_available=True):
            sim.graph.set_charging_available(station.id, False)

        self.assertIsNone(sim._drone_next(drone))


if __name__ == "__main__":
    unittest.main()
