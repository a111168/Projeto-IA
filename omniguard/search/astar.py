"""A* search (informed): procura_aStar of worksheet 3."""

from .path import rebuild


def astar(building, start, goals, heuristic, danger={}):
    """Finds the cheapest path if the heuristic never overestimates: f(n) = g(n) + h(n).

    `danger` is an extra cost for some nodes, used by the intruders who avoid drones.
    """
    # open_list is a list of nodes which have been visited, but whose neighbors
    # haven't all been inspected, starts off with the start node
    # closed_list is a list of nodes which have been visited
    # and whose neighbors have been inspected
    open_list = {start}
    closed_list = set()

    # g contains current distances from start_node to all other nodes
    # and h the heuristic of each node
    g = {start: 0}
    h = {start: heuristic(building, start, goals)}

    # parents contains an adjacency map of all nodes
    parents = {start: None}

    expanded = 0
    while len(open_list) > 0:
        # find a node with the lowest value of f() - evaluation function
        n = min(open_list, key=lambda v: (g[v] + h[v], v))

        # if the current node is a goal then reconstruct the path from it to the start
        if n in goals:
            return rebuild(parents, n), g[n], expanded

        # for all neighbors of the current node do
        expanded += 1
        for (m, weight) in building.neighbors(n):
            weight += danger.get(m, 0)

            # if the neighbor isn't in both open_list and closed_list
            # add it to open_list and note n as its parent
            if m not in open_list and m not in closed_list:
                open_list.add(m)
                parents[m] = n
                g[m] = g[n] + weight
                h[m] = heuristic(building, m, goals)

            # otherwise, check if it's quicker to first visit n, then m
            # and if it is, update parent data and g data
            # and if the node was in the closed_list, move it to open_list
            elif g[m] > g[n] + weight:
                g[m] = g[n] + weight
                parents[m] = n
                if m in closed_list:
                    closed_list.remove(m)
                    open_list.add(m)

        # remove n from the open_list, and add it to closed_list
        # because all of his neighbors were inspected
        open_list.remove(n)
        closed_list.add(n)

    return [], 0, expanded
