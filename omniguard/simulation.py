"""Simulation of a mission, tick by tick."""

import random
from copy import copy

from .agents import Drone, Intruder
from .scenario import DYNAMICS, LEVELS, generate_building
from .search import astar, static_distance

MAX_TICKS = 200
RESERVE = 25  # with less battery than this, a drone goes to a station
CHARGE = 20  # battery that a station gives in each tick
ALARM = 10  # ticks that the barriers stay closed after a theft


class Simulation:
    def __init__(self, level, seed, strategy, search=astar, heuristic=static_distance,
                 drones=("scout", "heavy"), profiles=("opportunist", "evasive"),
                 distribution="spread", dynamics="normal", adaptation="on"):
        self.strategy, self.search, self.heuristic = strategy, search, heuristic
        self.tick = self.cost = self.capture_time = self.expanded = self.searches = 0

        # Everything about the mission is drawn here, before it starts: with the same seed,
        # all the strategies face the same intruders and changes of doors and stations.
        level, self.rng = LEVELS[level], random.Random(seed)
        self.building = generate_building(level, self.rng, distribution)
        places = self.building.places
        self.drones = [
            Drone(places["base"][i % len(places["base"])], kind) for i, kind in enumerate(drones)
        ]
        self.intruders = [  # two at the start and the others during the mission
            Intruder(self.rng.choice(places["exit"]), profiles[i % len(profiles)],
                     entry=1 if i < 2 else self.rng.randint(5, 40))
            for i in range(level["intruders"])
        ]
        self.known = self.building
        if adaptation == "off":
            self.known = copy(self.building)
            self.known.closed = set()
        chance = level["change"] * DYNAMICS[dynamics]
        self.changes = [
            [n for n in places["door"] + places["station"] if self.rng.random() < chance]
            for _ in range(MAX_TICKS)
        ]
        self.alarm_ticks = ALARM * DYNAMICS[dynamics]
        self.off = set()  # doors that should be closed and stations that are not working
        self.alarm = 0  # the barriers stay closed until this tick

    def run(self):
        while not self.finished():
            self.step()
        return self.results()

    def finished(self):
        return self.tick == MAX_TICKS or all(i.status != "active" for i in self.intruders)

    def step(self):
        """The building changes, the drones look and decide, and then everybody moves.

        The intruders move first, so the drones do not know yet where they went.
        """
        self.change_building()
        self.tick += 1
        self.capture()  # somebody may have entered where a drone was waiting
        self.look()
        self.strategy(self)
        for intruder in self.active():
            self.move_intruder(intruder)
        for drone in self.drones:
            self.move_drone(drone)

    def change_building(self):
        """Doors and stations change at random, and the barriers close after a theft.

        What cannot close now, because somebody is in the way, closes as soon as possible.
        """
        self.off ^= set(self.changes[self.tick])
        should_close = self.off & set(self.building.places["door"])
        if self.tick < self.alarm:
            should_close |= set(self.building.places["barrier"])
        for node in sorted(should_close ^ self.building.closed):
            self.building.toggle(node, [a.node for a in self.drones + self.active()])

    def stations(self):
        """Stations that are working now."""
        return [s for s in self.building.places["station"] if s not in self.off]

    def active(self):
        """Intruders who are inside the building."""
        return [i for i in self.intruders if i.status == "active" and i.entry <= self.tick]

    # what the drones know

    def look(self):
        """Update where each intruder was last seen."""
        drones = [d.node for d in self.drones]
        for intruder in self.active():
            if any(self.building.sees(d.node, intruder.node, d.vision) for d in self.drones):
                intruder.seen = (intruder.node, self.tick)
            elif intruder.seen and intruder.seen[0] in drones:
                intruder.seen = None  # a drone went there and found nobody

    def sightings(self):
        """Where and when each intruder was last seen, for those who are known."""
        return [i.seen for i in self.active() if i.seen]

    def route(self, start, goals):
        """Path found by the search algorithm of the drones."""
        path, cost, expanded = self.search(self.known, start, goals, self.heuristic)
        self.searches += 1
        self.expanded += expanded
        return path

    # movement

    def move(self, agent, path):
        """Go through the corridors that the speed and the battery allow in this tick."""
        agent.saved += agent.speed
        for node in path[1:]:
            if node in self.building.closed:
                break
            cost = self.building.path_cost([agent.node, node])
            if cost > min(agent.saved, agent.battery):
                return
            agent.saved -= cost
            agent.battery -= cost
            agent.node = node
            if self.capture():
                return
        agent.saved = 0  # there is nowhere else to go

    def capture(self):
        """Capture the intruders who are in the same node as a drone."""
        drones = [d.node for d in self.drones]
        caught = [i for i in self.active() if i.node in drones]
        for intruder in caught:
            intruder.status = "captured"
            self.capture_time += self.tick - intruder.entry
        return caught

    def move_intruder(self, intruder):
        """Follow its plan, and steal or leave on arrival."""
        building = self.building
        path = intruder.plan(building, self.drones)
        self.move(intruder, path)
        if intruder.status == "captured":
            return
        if intruder.leaving(building):
            if intruder.node in building.places["exit"]:
                intruder.status = "escaped"
        elif path and intruder.node == path[-1] and intruder.node in building.assets:
            intruder.loot.append(building.assets.pop(intruder.node))
            intruder.seen = (intruder.node, self.tick)  # the theft sets off the alarm
            self.alarm = self.tick + self.alarm_ticks

    def move_drone(self, drone):
        """Go to its goal, or to the nearest working station when the battery is low."""
        stations = self.stations()
        if drone.battery < RESERVE:
            drone.charging = True
        if drone.charging and drone.node in stations:
            drone.battery = min(drone.full, drone.battery + CHARGE)
            drone.charging = drone.battery < drone.full
            return
        before = drone.battery
        self.move(drone, self.route(drone.node, stations if drone.charging else [drone.goal]))
        self.cost += drone.cost * (before - drone.battery)

    def results(self):
        return {
            "intruders": len(self.intruders),
            "captured": sum(i.status == "captured" for i in self.intruders),
            "capture_time": self.capture_time,
            "stolen": sum(sum(i.loot) for i in self.intruders if i.status == "escaped"),
            "cost": self.cost,
            "expanded": self.expanded,
            "searches": self.searches,
        }
