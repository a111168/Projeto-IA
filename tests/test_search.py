from __future__ import annotations

from functools import partial
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.environment import BuildingGraph, Difficulty, Node, NodeType, generate_scenario
from omniguard.search import (
    SearchProblem, StaticDistanceHeuristic,
    astar, bfs, dfs, greedy, manhattan, one_step_lookahead, ucs,
)

ALGORITHMS = {
    "bfs": bfs, "dfs": dfs, "ucs": ucs,
    "greedy": partial(greedy, heuristic=manhattan), "astar": partial(astar, heuristic=manhattan),
}


def _graph(positions: dict[str, tuple[float, float]], *edges) -> BuildingGraph:
    graph = BuildingGraph()
    for name, pos in positions.items():
        graph.add_node(Node(name, NodeType.CORRIDOR, pos))
    for edge in edges:
        graph.add_edge(*edge)
    return graph


class TestSearch(unittest.TestCase):
    def test_all_algorithms_on_changing_buildings(self) -> None:
        for seed in range(5):
            scenario = generate_scenario(Difficulty.HARD, seed)
            graph, manager = scenario.graph, scenario.create_dynamic_manager()
            heuristics = [manhattan, one_step_lookahead, StaticDistanceHeuristic()]
            rng = random.Random(seed)
            for tick in range(1, 41):
                manager.step(tick)
                start, goal = rng.sample([n.id for n in graph.all_nodes() if not n.is_blocked], 2)
                problem = SearchProblem(graph, start, [goal])
                best = ucs(problem)
                for h in heuristics:  # A* is optimal with every heuristic
                    self.assertAlmostEqual(astar(problem, h).cost, best.cost)
                    self._check_consistent(graph, h(graph, problem.goals))
                others = [bfs(problem), dfs(problem)] + [greedy(problem, h) for h in heuristics]
                for result in others:
                    self.assertEqual(result.found, best.found)
                    self.assertGreaterEqual(result.cost, best.cost - 1e-9)
                    if result.found:
                        self._check_path(problem, goal, result)

    def _check_consistent(self, graph, h) -> None:
        for node in graph.all_nodes():
            for nbr, cost in graph.neighbors(node.id):
                self.assertLessEqual(h(node.id), cost + h(nbr) + 1e-9)

    def _check_path(self, problem, goal, result) -> None:
        self.assertEqual((result.path[0], result.path[-1]), (problem.start, goal))
        steps = zip(result.path, result.path[1:])
        cost = sum(dict(problem.successors(a))[b] for a, b in steps)
        self.assertAlmostEqual(result.cost, cost)

    def test_what_each_algorithm_prefers(self) -> None:
        # From s to g: a direct but expensive corridor, a cheap way through a and
        # b, and a long way through c, d, e and f, which is the first branch of s.
        graph = _graph(
            {"s": (0, 0), "g": (2, 0), "a": (0, 1), "b": (2, 1),
             "c": (0, -1), "d": (0, -2), "e": (2, -2), "f": (2, -1)},
            ("s", "c", 1), ("c", "d", 1), ("d", "e", 2), ("e", "f", 1), ("f", "g", 1),
            ("s", "a", 1), ("a", "b", 2), ("b", "g", 1), ("s", "g", 9),
        )
        problem = SearchProblem(graph, "s", ["g"])
        results = {name: search(problem) for name, search in ALGORITHMS.items()}
        found = {name: ("".join(r.path), r.cost) for name, r in results.items()}
        self.assertEqual(found, {
            "dfs": ("scdefg", 6),  # the first branch
            "bfs": ("sg", 9), "greedy": ("sg", 9),  # fewest moves; closest to the goal
            "ucs": ("sabg", 4), "astar": ("sabg", 4),  # lowest cost
        })

    def test_no_goals(self) -> None:
        graph = _graph({"a": (0, 0), "b": (1, 0)}, ("a", "b"))
        for name, search in ALGORITHMS.items():
            with self.subTest(name):
                self.assertFalse(search(SearchProblem(graph, "a", [])).found)

    def test_closed_door_and_replanning_after_it_opens(self) -> None:
        graph = _graph(
            {"start": (0, 0), "door": (1, 0), "goal": (2, 0)}, ("start", "door"), ("door", "goal")
        )
        problem = SearchProblem(graph, "start", ["goal"])
        for name, search in ALGORITHMS.items():
            with self.subTest(name):
                graph.get_node("door").is_blocked = True
                self.assertIsNone(search(problem).path)
                graph.get_node("door").is_blocked = False
                self.assertEqual(search(problem).path, ["start", "door", "goal"])


if __name__ == "__main__":
    unittest.main()
