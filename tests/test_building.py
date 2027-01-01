import random
import unittest

from omniguard.building import Building
from omniguard.scenario import LEVELS, generate_building
from omniguard.search import bfs


class TestBuilding(unittest.TestCase):
    def test_what_can_close(self):
        # exit -- door -- room -- end
        building = Building()
        for x in range(3):
            building.add_edge((x, 0), (x + 1, 0), 1)
        building.places["exit"] = [(0, 0)]
        door, room = (1, 0), (2, 0)

        building.toggle(door, occupied=[door])  # somebody is there
        self.assertEqual(building.closed, set())
        building.toggle(door, occupied=[room])  # somebody would be trapped
        self.assertEqual(building.closed, set())
        building.toggle(door, occupied=[(0, 0)])
        self.assertEqual(building.closed, {door})
        self.assertEqual(building.neighbors(room), [((3, 0), 1)])
        building.toggle(door, occupied=[(0, 0)])
        self.assertEqual(building.closed, set())

    def test_what_is_seen(self):
        building = Building()
        for x in range(4):  # a corridor and, next to (0, 0), the start of another one
            building.add_edge((x, 0), (x + 1, 0), 1)
        building.add_edge((0, 0), (0, 1), 1)
        building.add_edge((0, 1), (0, 2), 1)
        building.add_edge((2, 0), (2, 1), 1)
        self.assertTrue(building.sees((0, 0), (3, 0), 3))
        self.assertTrue(building.sees((3, 0), (0, 0), 3))
        self.assertFalse(building.sees((0, 0), (4, 0), 3))  # too far
        self.assertFalse(building.sees((1, 0), (0, 1), 3))  # around the corner
        self.assertFalse(building.sees((0, 1), (2, 1), 3))  # a shelf in between
        building.closed = {(1, 0)}
        self.assertFalse(building.sees((0, 0), (3, 0), 3))  # a closed door in between

    def test_generated_buildings(self):
        for name, level in LEVELS.items():
            building = generate_building(level, random.Random(1))
            places = [n for nodes in building.places.values() for n in nodes]
            self.assertEqual(len(places), len(set(places)))  # one kind per node
            for kind, nodes in building.places.items():
                self.assertEqual(len(nodes), level[kind])
            for node in building.graph:  # everything is connected
                self.assertTrue(bfs(building, node, building.places["exit"][:1])[0], name)

    def test_only_the_assets_move_when_they_are_clustered(self):
        def largest_distance(building):
            assets = building.places["asset"]
            return max(building.distance(a, b) for a in assets for b in assets)

        for seed in range(10):
            spread, clustered = (generate_building(LEVELS["hard"], random.Random(seed), d)
                                 for d in ("spread", "clustered"))
            self.assertLess(largest_distance(clustered), largest_distance(spread))
            places = [n for nodes in clustered.places.values() for n in nodes]
            self.assertEqual(len(places), len(set(places)))
            self.assertEqual(set(clustered.assets), set(clustered.places["asset"]))
            del spread.places["asset"], clustered.places["asset"]
            self.assertEqual(spread.places, clustered.places)


if __name__ == "__main__":
    unittest.main()
