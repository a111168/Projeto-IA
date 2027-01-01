"""Heuristics: estimated cost from a node to the nearest goal.

None of them overestimates, because no corridor costs less than 1 and closing
doors can only make a path longer. So A* always finds the cheapest path.
"""

from functools import lru_cache
import math


def manhattan(building, node, goals):
    """Reference: the distance if there were no walls."""
    return min((building.distance(node, goal) for goal in goals), default=0)


def one_step_lookahead(building, node, goals):
    """Own: cost of the best next corridor, plus Manhattan from there.

    It sees the closed doors and the slow corridors around the node.
    """
    if node in goals:
        return 0
    return min(
        (cost + manhattan(building, m, goals) for m, cost in building.neighbors(node)),
        default=math.inf,
    )


def static_distance(building, node, goals):
    """Own: the real cost if every door were open (relaxed problem)."""
    return min((costs_to(goal, building)[node] for goal in goals), default=0)


@lru_cache(maxsize=500)  # doors do not matter here, so each table is computed only once
def costs_to(goal, building):
    """Cost of going from every node to the goal with everything open."""
    costs = {goal: 0}
    fila = [goal]
    while fila:
        n = fila.pop(0)
        for m, weight in building.graph[n]:
            if m not in costs or costs[n] + weight < costs[m]:
                costs[m] = costs[n] + weight
                fila.append(m)
    return costs
