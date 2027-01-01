import unittest

from omniguard.agents import Intruder
from omniguard.building import Building
from omniguard.scenario import LEVELS
from omniguard.search import SEARCHES, bfs
from omniguard.simulation import ALARM, CHARGE, RESERVE, Simulation
from omniguard.strategies import (cooperative_interception, direct_pursuit,
                                  independent_interception, predict)


def stand_still(sim):
    pass


def corridor(drone, intruder):
    """Simulation in a corridor of 30 nodes, with a drone and an intruder where we want."""
    sim = Simulation("easy", 0, stand_still, drones=("scout",), profiles=("opportunist",))
    sim.building = Building()
    for x in range(29):
        sim.building.add_edge((x, 0), (x + 1, 0), 1)
    sim.building.places = {"exit": [(29, 0)], "station": [], "door": [], "barrier": []}
    sim.tick = 1
    sim.intruders = sim.intruders[:1]
    sim.drones[0].node, sim.intruders[0].node = (drone, 0), (intruder, 0)
    return sim, sim.drones[0], sim.intruders[0]


class TestSimulation(unittest.TestCase):
    def test_agents_move_at_their_speed(self):
        sim, drone, intruder = corridor(0, 29)
        for tick in range(10):
            sim.move(drone, [(x, 0) for x in range(drone.node[0], 25)])
        self.assertAlmostEqual(drone.node[0] + drone.saved, 10 * drone.speed)
        self.assertEqual(drone.battery, drone.full - drone.node[0])

    def test_capture_by_moving_into_each_other(self):
        sim, drone, intruder = corridor(5, 6)
        sim.move(drone, [(5, 0), (6, 0), (7, 0)])
        self.assertEqual((intruder.status, drone.node), ("captured", (6, 0)))

        sim, drone, intruder = corridor(5, 6)
        sim.move(intruder, [(6, 0), (5, 0), (4, 0)])
        self.assertEqual((intruder.status, intruder.node), ("captured", (5, 0)))

    def test_capture_of_who_enters_where_a_drone_waits(self):
        sim, drone, intruder = corridor(29, 29)
        sim.step()
        self.assertEqual(intruder.status, "captured")

    def test_each_profile_steals_in_its_own_way(self):
        # cheap asset -- o -- intruder -- o -- o -- valuable asset
        sim, drone, intruder = corridor(29, 10)
        sim.building.assets = {(8, 0): 100, (13, 0): 500}
        for profile, target in (("opportunist", (8, 0)), ("evasive", (13, 0))):
            path = Intruder((10, 0), profile, entry=1).plan(sim.building, [])
            self.assertEqual(path[-1], target)

    def test_the_evasive_only_steals_what_it_wants(self):
        # exit -- evasive -- cheap asset -- valuable asset
        sim, drone, intruder = corridor(29, 1)
        sim.building.places["exit"], sim.drones = [(0, 0)], []
        sim.building.assets = {(5, 0): 100, (9, 0): 500}
        sim.intruders = [Intruder((1, 0), "evasive", entry=1)]
        sim.run()
        self.assertEqual((sim.intruders[0].status, sim.intruders[0].loot), ("escaped", [500]))

    def test_the_evasive_never_goes_through_a_drone_that_it_sees(self):
        # evasive -- o -- drone -- o -- asset and exit: it waits
        sim, drone, intruder = corridor(12, 10)
        sim.building.assets = {(14, 0): 500}
        evasive = Intruder((10, 0), "evasive", entry=1)
        self.assertEqual(evasive.plan(sim.building, [drone]), [])
        self.assertEqual(evasive.plan(sim.building, [])[-1], (14, 0))

    def test_the_drones_go_to_an_intruder_who_is_trapped(self):
        # dead end -- evasive -- o -- o -- drone -- ... -- exit
        for strategy in (cooperative_interception, independent_interception, direct_pursuit):
            sim, drone, intruder = corridor(4, 1)
            sim.strategy, sim.intruders = strategy, [Intruder((1, 0), "evasive", entry=1)]
            for tick in range(6):
                sim.step()
            self.assertEqual(sim.intruders[0].status, "captured")

    def test_barriers_close_for_some_ticks_after_a_theft(self):
        sim, drone, intruder = corridor(0, 20)
        barrier = (10, 0)
        sim.drones, sim.building.places["barrier"] = [], [barrier]
        sim.building.assets = {(20, 0): 100, (28, 0): 100}
        sim.step()  # it steals the asset where it is
        self.assertEqual((intruder.loot, sim.building.closed), ([100], set()))
        for tick in range(ALARM):
            sim.change_building()
            self.assertEqual(sim.building.closed, {barrier})
            sim.tick += 1
        sim.change_building()
        self.assertEqual(sim.building.closed, set())

    def test_a_door_closes_when_nobody_is_in_the_way(self):
        sim, drone, intruder = corridor(5, 20)
        door = (5, 0)
        sim.building.places["door"], sim.changes = [door], [[]] * len(sim.changes)
        sim.off = {door}
        sim.change_building()
        self.assertEqual(sim.building.closed, set())  # the drone is there
        drone.node = (6, 0)
        sim.change_building()
        self.assertEqual(sim.building.closed, {door})

    def test_a_station_out_of_service_does_not_recharge_but_lets_everybody_through(self):
        sim, drone, intruder = corridor(5, 20)
        station = (5, 0)
        sim.building.places["station"], sim.off = [station], {station}
        drone.charging, drone.battery = True, 10
        sim.change_building()
        sim.move_drone(drone)
        self.assertEqual((drone.battery, sim.building.closed), (10, set()))
        sim.off = set()
        sim.move_drone(drone)
        self.assertEqual(drone.battery, 10 + CHARGE)

    def test_without_drones_everybody_steals_and_escapes(self):
        for level in LEVELS:
            sim = Simulation(level, 3, stand_still, drones=())
            sim.run()
            for intruder in sim.intruders:
                self.assertEqual(intruder.status, "escaped")
                if sim.building.assets:
                    self.assertEqual(len(intruder.loot), intruder.quota)

    def test_everybody_always_has_a_way_out(self):
        sim = Simulation("hard", 5, cooperative_interception)
        while not sim.finished():
            sim.step()
            for agent in sim.drones + sim.active():
                self.assertTrue(bfs(sim.building, agent.node, sim.building.places["exit"])[0])
                self.assertNotIn(agent.node, sim.building.closed)
                self.assertGreaterEqual(agent.battery, 0)

    def test_drone_recharges_when_the_battery_is_low(self):
        sim = Simulation("easy", 0, stand_still)
        sim.changes = [[]] * len(sim.changes)
        drone = sim.drones[0]
        drone.battery = RESERVE - 1
        for tick in range(20):
            sim.move_drone(drone)
        self.assertIn(drone.goal, sim.building.places["base"])
        self.assertGreater(drone.battery, RESERVE)

    def test_same_seed_gives_the_same_mission(self):
        for level in LEVELS:
            first, second = (Simulation(level, 7, cooperative_interception) for _ in range(2))
            self.assertEqual(first.run(), second.run())
            other = Simulation(level, 7, direct_pursuit)  # the events do not depend on the drones
            self.assertEqual(first.changes, other.changes)

    def test_every_algorithm_can_guide_the_drones(self):
        for search in SEARCHES:
            for strategy in (direct_pursuit, cooperative_interception):
                results = Simulation("medium", 2, strategy, search).run()
                self.assertGreater(results["expanded"], 0)

    def test_the_drones_go_to_the_routes_of_the_intruder(self):
        sim = Simulation("medium", 4, cooperative_interception)
        asset = sim.building.places["asset"][0]
        sim.intruders[0].entry, sim.intruders[0].seen = 0, (asset, 0)
        cooperative_interception(sim)
        routes = predict(sim, asset, 0)
        for drone in sim.drones:
            self.assertTrue(any(drone.goal in route for route in routes))

    def test_a_drone_that_is_recharging_keeps_its_goal_and_does_not_count(self):
        sim = Simulation("medium", 1, stand_still)
        recharging, other = sim.drones
        recharging.charging = True
        goal = recharging.goal
        cooperative_interception(sim)
        together = other.goal
        self.assertEqual(recharging.goal, goal)
        other.goal, sim.drones = other.node, [other]
        cooperative_interception(sim)
        self.assertEqual(other.goal, together)

    def test_only_cooperation_separates_the_drones(self):
        # two equal drones in the same place
        sim = Simulation("medium", 1, stand_still, drones=("scout", "scout"))
        first, second = sim.drones
        second.node = second.goal = first.node
        independent_interception(sim)
        self.assertEqual(first.goal, second.goal)
        cooperative_interception(sim)
        self.assertNotEqual(first.goal, second.goal)


if __name__ == "__main__":
    unittest.main()
