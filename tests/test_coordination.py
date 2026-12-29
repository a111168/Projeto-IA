from __future__ import annotations

from itertools import product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.coordination import OPTIMIZERS, CooperativeInterception
from omniguard.environment import Difficulty, ScenarioGenerator
from omniguard.simulation import Simulation
from omniguard.simulation.metrics import ENERGY_COST_PER_UNIT


class TestCoordination(unittest.TestCase):
    def test_optimizers_never_worsen_the_start(self) -> None:
        rng = random.Random(0)
        table = {s: rng.random() for s in product(range(5), repeat=3)}
        for optimizer in OPTIMIZERS.values():
            result = optimizer(table.__getitem__, (0, 0, 0), 5, random.Random(1))
            self.assertGreaterEqual(table[result], table[(0, 0, 0)])

    def test_optimizers_find_separable_optimum(self) -> None:
        def score(s):
            return -sum((x - 3) ** 2 for x in s)

        for optimizer in OPTIMIZERS.values():
            self.assertEqual(optimizer(score, (0, 0, 0), 5, random.Random(1)), (3, 3, 3))

    def test_strategy_runs_reproducibly(self) -> None:
        scenario = ScenarioGenerator.from_difficulty(Difficulty.HARD, seed=2).freeze_dynamics(100)
        for name in OPTIMIZERS:
            strategy = CooperativeInterception(name)
            first = Simulation(scenario, strategy).run(100)
            self.assertEqual(first, Simulation(scenario, strategy).run(100))

    def test_arrival_estimate_includes_operating_and_energy_cost(self) -> None:
        scenario = ScenarioGenerator.from_difficulty(Difficulty.EASY, seed=1)
        sim = Simulation(scenario, drone_types=("scout",), intruder_profiles=())
        drone = sim.drones[0]
        target, edge_cost = sim.graph.neighbors(drone.node)[0]

        eta, projected_cost = CooperativeInterception()._arrival(sim, drone, target)
        expected_cost = (
            eta * drone.kind.cost_per_tick
            + edge_cost * drone.kind.energy_per_unit * ENERGY_COST_PER_UNIT
        )

        self.assertAlmostEqual(projected_cost, expected_cost)

    def test_operating_cost_breaks_equal_capture_score_ties(self) -> None:
        strategy = CooperativeInterception(operational_cost_weight=0.01)

        cheaper = strategy._assignment_score(0.8, 0.0, 10.0)
        costlier = strategy._assignment_score(0.8, 0.0, 20.0)

        self.assertGreater(cheaper, costlier)

    def test_pursuit_weight_must_be_a_probability(self) -> None:
        with self.assertRaises(ValueError):
            CooperativeInterception(pursuit_weight=2.0)


if __name__ == "__main__":
    unittest.main()