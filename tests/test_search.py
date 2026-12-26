from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.environment import Difficulty, ScenarioGenerator
from omniguard.search import (
    CongestionScaledHeuristic, SearchProblem, StaticDistanceHeuristic,
    astar, breadth_first, manhattan, uniform_cost,
)


class TestSearch(unittest.TestCase):
    def test_admissible_heuristics_are_optimal_under_dynamics(self) -> None:
        for seed in range(5):
            sc = ScenarioGenerator.from_difficulty(Difficulty.HARD, seed=seed)
            g, manager = sc.graph, sc.create_dynamic_manager()
            static = StaticDistanceHeuristic()
            rng = random.Random(seed)
            for tick in range(1, 41):
                manager.step(tick)
                start, goal = rng.sample([n.id for n in g.all_nodes() if n.is_traversable], 2)
                problem = SearchProblem(g, start, [goal])
                best = uniform_cost(problem)
                self.assertTrue(best.found)
                for h in (manhattan, static):
                    self.assertAlmostEqual(astar(problem, h).cost, best.cost)
                for other in (breadth_first(problem), astar(problem, CongestionScaledHeuristic())):
                    self.assertGreaterEqual(other.cost, best.cost - 1e-9)

    def test_no_goals(self) -> None:
        sc = ScenarioGenerator.from_difficulty(Difficulty.EASY, seed=1)
        start = sc.graph.drone_bases()[0].id
        self.assertFalse(uniform_cost(SearchProblem(sc.graph, start, [])).found)


if __name__ == "__main__":
    unittest.main()
