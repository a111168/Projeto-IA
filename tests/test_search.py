from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.environment import BuildingGraph, Difficulty, Node, NodeType, ScenarioGenerator
from omniguard.search import (
    OneStepLookaheadHeuristic, SearchProblem, StaticDistanceHeuristic,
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
                if not best.found:
                    for h in (manhattan, static):
                        self.assertFalse(astar(problem, h).found)
                    continue
                for h in (manhattan, static, OneStepLookaheadHeuristic()):
                    self.assertAlmostEqual(astar(problem, h).cost, best.cost)
                self.assertGreaterEqual(breadth_first(problem).cost, best.cost - 1e-9)
                self._check_consistent(g, frozenset([goal]), static)

    def _check_consistent(self, graph, goals, static) -> None:
        for factory in (static, OneStepLookaheadHeuristic()):
            h = factory(graph, goals)
            for node in graph.all_nodes():
                for nbr, cost in graph.neighbors(node.id):
                    self.assertLessEqual(h(node.id), cost + h(nbr) + 1e-9)

    def test_no_goals(self) -> None:
        sc = ScenarioGenerator.from_difficulty(Difficulty.EASY, seed=1)
        start = sc.graph.drone_bases()[0].id
        self.assertFalse(uniform_cost(SearchProblem(sc.graph, start, [])).found)

    def test_unreachable_goal_and_replanning_after_door_opens(self) -> None:
        graph = BuildingGraph()
        graph.add_node(Node("start", NodeType.DRONE_BASE, (0.0, 0.0)))
        graph.add_node(Node("door", NodeType.DOOR, (1.0, 0.0)))
        graph.add_node(Node("goal", NodeType.ASSET, (2.0, 0.0)))
        graph.add_edge("start", "door")
        graph.add_edge("door", "goal")
        problem = SearchProblem(graph, "start", ["goal"])

        graph.set_node_blocked("door", True)
        blocked_result = uniform_cost(problem)
        self.assertFalse(blocked_result.found)
        self.assertIsNone(blocked_result.path)

        graph.set_node_blocked("door", False)
        replanned = uniform_cost(problem)
        self.assertTrue(replanned.found)
        self.assertEqual(replanned.path, ["start", "door", "goal"])

    def test_cost_scales_follow_building_changes(self) -> None:
        graph = BuildingGraph()
        graph.add_node(Node("a", NodeType.CORRIDOR, (0.0, 0.0)))
        graph.add_node(Node("b", NodeType.CORRIDOR, (1.0, 0.0)))
        graph.add_edge("a", "b", base_cost=2.0)
        self.assertEqual(graph.cost_scales(), (2.0, 1.0))
        graph.set_edge_cost_multiplier("a", "b", 0.5)
        self.assertEqual(graph.cost_scales(), (1.0, 0.5))


if __name__ == "__main__":
    unittest.main()