"""Strategies: they choose the goal of every drone in each tick."""

from .search import hill_climbing

INTRUDER_SPEED = 1.2  # a guess: the drones do not know the real one
NOT_CUT = 100  # what a route costs if no drone goes there


def direct_pursuit(sim):
    """Reference, without cooperation: go after the nearest intruder, or patrol the assets."""
    seen = [node for node, tick in sim.sightings()]
    assets = list(sim.building.assets)
    for drone in sim.drones:
        if seen:
            drone.goal = min(seen, key=lambda node: sim.building.distance(drone.node, node))
        elif assets and (drone.goal not in assets or drone.goal == drone.node):
            drone.goal = sim.rng.choice(assets)


def cooperative_interception(sim):
    """Own strategy: predict the routes of the intruders and share them among the drones.

    1. Predict: whoever was seen goes to an asset or to an exit. If nobody was seen,
       the drones prepare for somebody entering by any of the exits.
    2. The nodes of those routes are the targets where a drone can cut them.
    3. Hill climbing chooses the targets of all the drones together.
    4. A drone that is already in its target goes to the intruder that it sees.
    """
    intercept(sim, sim.drones)


def independent_interception(sim):
    """The same without cooperation, to measure what it adds: each drone chooses by itself."""
    for drone in sim.drones:
        intercept(sim, [drone])


def intercept(sim, drones):
    """Choose together the targets of these drones, except those that are recharging."""
    drones = [d for d in drones if not d.charging]
    if not drones:
        return
    exits = sim.building.places["exit"]
    routes = []
    for node, tick in sim.sightings() or [(node, sim.tick) for node in exits]:
        routes += predict(sim, node, tick)
    targets = sorted({node for route in routes for node in route})
    arrival = {
        (drone, node): sim.heuristic(sim.building, drone.node, [node]) / drone.speed
        for drone in drones for node in targets
    }

    def evaluate(solution):
        """Ticks until each route is cut, plus a little for the cost of going there."""
        chosen = list(zip(drones, solution))
        total = sum(0.1 * drone.cost * arrival[drone, node] for drone, node in chosen)
        for route in routes:
            cuts = [NOT_CUT]
            for drone, node in chosen:
                if node in route:
                    delay = max(0, arrival[drone, node] - route[node])
                    cuts.append(route[node] + 10 * delay)  # late, it may not find the intruder
            total += min(cuts)
        return total

    start = [
        drone.goal if drone.goal in targets else min(targets, key=lambda n: arrival[drone, n])
        for drone in drones
    ]
    for drone, node in zip(drones, hill_climbing(start, targets, evaluate)):
        drone.goal = node
        if node == drone.node:  # if it only waited, a trapped intruder would wait too
            visible = [n for n, tick in sim.sightings()
                       if tick == sim.tick and sim.building.sees(node, n, drone.vision)]
            if visible:
                drone.goal = min(visible, key=lambda n: sim.building.distance(node, n))


def predict(sim, node, tick):
    """Routes of an intruder seen in a node: {node: ticks from now until it gets there}."""
    building = sim.building
    goals = [building.places["exit"]]
    if building.assets:
        goals.append([likely_asset(building, node)])
    routes = []
    for goal in goals:
        path = sim.route(node, goal) or [node]  # without a way out, it is still there
        route = {}
        for i, n in enumerate(path):
            route[n] = tick - sim.tick + building.path_cost(path[:i + 1]) / INTRUDER_SPEED
        routes.append(route)
    return routes


def likely_asset(building, node):
    """A guess of what an intruder wants: the highest value for the distance.

    The drones do not know its profile, which decides what it really steals.
    """
    return max(building.assets, key=lambda a: building.assets[a] / (1 + building.distance(node, a)))
