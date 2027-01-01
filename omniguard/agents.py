"""Drones and intruders."""

import math

from .search import astar, manhattan

# speed: distance per tick; battery: distance until it is empty;
# cost: per unit of distance; vision: how far it sees the intruders
DRONES = {
    "scout": {"speed": 1.6, "battery": 60, "cost": 1.5, "vision": 4},
    "heavy": {"speed": 1.2, "battery": 90, "cost": 1.0, "vision": 3},
}

# steals: which asset it goes to; quota: how many it steals before leaving;
# vision: how far it sees the drones to avoid them
INTRUDERS = {
    "opportunist": {"speed": 1.3, "steals": "nearest", "quota": 3, "vision": 0},
    "evasive": {"speed": 1.1, "steals": "most valuable", "quota": 1, "vision": 4},
}


class Agent:
    def __init__(self, node, speed, vision, battery=math.inf):
        self.node = node
        self.speed = speed
        self.vision = vision
        self.battery = battery
        self.saved = 0  # distance it can still cover, kept for the next tick


class Drone(Agent):
    def __init__(self, node, kind):
        drone = DRONES[kind]
        super().__init__(node, drone["speed"], drone["vision"], drone["battery"])
        self.full = drone["battery"]
        self.cost = drone["cost"]
        self.charging = False
        self.goal = node  # chosen by the strategy


class Intruder(Agent):
    def __init__(self, node, profile, entry):
        intruder = INTRUDERS[profile]
        super().__init__(node, intruder["speed"], intruder["vision"])
        self.steals = intruder["steals"]
        self.quota = intruder["quota"]
        self.entry = entry  # tick at which it enters
        self.loot = []  # values of the assets it stole
        self.status = "active"  # then "captured" or "escaped"
        self.seen = None  # (node, tick) where the drones last knew it was

    def leaving(self, building):
        return len(self.loot) == self.quota or not building.assets

    def plan(self, building, drones):
        """Path to the asset it wants, or to an exit if it is leaving or no asset is safe.

        Going through a node close to a drone that it sees costs 4 more, and it never goes
        through the drone: if there is no other way, the path is empty and it waits.
        """
        near = [d.node for d in drones if building.sees(self.node, d.node, self.vision)]
        danger = {n: 4 for n in building.graph for d in near if building.distance(n, d) <= 2}
        danger.update({d: math.inf for d in near})
        assets = [a for a in building.assets if a not in danger]
        if assets and self.steals == "most valuable":
            assets = [max(assets, key=lambda a: building.assets[a])]
        if assets and not self.leaving(building):
            path, cost, expanded = astar(building, self.node, assets, manhattan, danger)
            if path and cost < math.inf:
                return path  # to the nearest of these assets
        exits = building.places["exit"]
        path, cost, expanded = astar(building, self.node, exits, manhattan, danger)
        return path if cost < math.inf else []
