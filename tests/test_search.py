import random
import unittest

from omniguard.building import Building
from omniguard.scenario import LEVELS, generate_building
from omniguard.search import HEURISTICS, SEARCHES, astar, bfs, dfs, greedy, hill_climbing, manhattan


def small_building():
    """Two ways from s to g: the direct one is expensive and the one through a, b and c is cheap.

        s --4-- d --4-- g
        |               |
        a ----- b ----- c      (all these corridors cost 1)
    """
    s, d, g, a, b, c = (0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)
    building = Building()
    for u, v, cost in ((s, a, 1), (s, d, 4), (d, g, 4), (a, b, 1), (b, c, 1), (c, g, 1)):
        building.add_edge(u, v, cost)
    return building, s, g, [s, d, g], [s, a, b, c, g]


class TestSearch(unittest.TestCase):
    def test_path_of_each_algorithm(self):
        building, s, g, direct, cheap = small_building()
        # path, cost and nodes expanded
        self.assertEqual(bfs(building, s, [g]), (direct, 8, 4))  # fewest moves
        self.assertEqual(dfs(building, s, [g]), (cheap, 4, 4))  # first branch
        self.assertEqual(greedy(building, s, [g], manhattan), (direct, 8, 2))  # closest to g
        self.assertEqual(astar(building, s, [g], manhattan), (cheap, 4, 4))  # lowest cost

    def test_closed_places(self):
        building, s, g, direct, cheap = small_building()
        building.closed = {(1, 1)}
        for search in SEARCHES:
            self.assertEqual(search(building, s, [g], manhattan)[0], direct)
        building.closed = {(1, 1), (1, 0)}
        for search in SEARCHES:
            self.assertEqual(search(building, s, [g], manhattan)[0], [])

    def test_astar_finds_the_cheapest_path_with_every_heuristic(self):
        for seed in range(20):
            rng = random.Random(seed)
            building = generate_building(LEVELS["hard"], rng)
            building.closed = set(rng.sample(building.places["door"], 7))
            start, goal = building.places["base"][0], building.places["exit"][0]
            best = astar(building, start, [goal], lambda *args: 0)[1]
            for h in HEURISTICS:
                self.assertEqual(astar(building, start, [goal], h)[1], best)
                self.assertLessEqual(h(building, start, [goal]), best)
            for search in SEARCHES:
                self.assertGreaterEqual(search(building, start, [goal], manhattan)[1], best)

    def test_hill_climbing(self):
        def evaluate(solution):
            return sum((x - 3) ** 2 for x in solution)

        self.assertEqual(hill_climbing([0, 5], range(6), evaluate), [3, 3])


if __name__ == "__main__":
    unittest.main()
