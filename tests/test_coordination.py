from __future__ import annotations

from itertools import product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.coordination import OPTIMIZERS, CooperativeInterception
from omniguard.environment import Difficulty, generate_scenario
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

    def test_optimizers_with_nothing_to_choose(self) -> None:
        for optimizer in OPTIMIZERS.values():
            self.assertEqual(optimizer(lambda s: 0.0, (), 5, random.Random(1)), ())
            self.assertEqual(optimizer(lambda s: 0.0, (0, 0), 1, random.Random(1)), (0, 0))

    def test_strategy_runs_reproducibly(self) -> None:
        scenario = generate_scenario(Difficulty.HARD, seed=2).freeze_dynamics(100)
        for name in OPTIMIZERS:
            strategy = CooperativeInterception(name)
            first = Simulation(scenario, strategy).run(100)
            self.assertEqual(first, Simulation(scenario, strategy).run(100))

    def test_arrival_estimate_includes_operating_and_energy_cost(self) -> None:
        sim = Simulation(generate_scenario(Difficulty.EASY, seed=1))
        drone = sim.drones[0]
        target, distance = sim.graph.neighbors(drone.node)[0]

        eta, cost = CooperativeInterception()._arrival(sim, drone, target)
        self.assertAlmostEqual(eta, distance / drone.kind.speed)
        self.assertAlmostEqual(
            cost,
            eta * drone.kind.cost_per_tick
            + distance * drone.kind.energy_per_unit * ENERGY_COST_PER_UNIT,
        )

    def test_chance_of_stopping_an_intruder(self) -> None:
        chance = CooperativeInterception()._chance
        self.assertEqual(chance(5.0, None), 0.0)  # it does not pass there
        self.assertEqual(chance(float("inf"), 3.0), 0.0)  # the drone cannot get there
        self.assertEqual(chance(0.0, 0.0), 1.0)
        self.assertEqual(chance(2.0, 6.0), chance(6.0, 6.0))  # arriving earlier is no better
        self.assertGreater(chance(6.0, 6.0), chance(9.0, 6.0))  # arriving late is worse

    def test_a_high_cost_weight_chooses_the_cheapest_targets(self) -> None:
        sim = Simulation(generate_scenario(Difficulty.MEDIUM, seed=1))
        seen_at = sim.graph.assets()[0].id
        sim.last_known["I1"] = seen_at
        strategy = CooperativeInterception(cost_weight=100.0)
        options = strategy._options([strategy._predict(sim, seen_at)])
        goals = strategy(sim)
        for drone in sim.drones:
            costs = {option: strategy._arrival(sim, drone, option)[1] for option in options}
            self.assertEqual(costs[goals[drone.id]], min(costs.values()))


if __name__ == "__main__":
    unittest.main()
