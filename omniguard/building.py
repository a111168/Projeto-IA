"""The building as a graph: nodes are positions (x, y) and edges are corridors with a cost."""

from .search import bfs


class Building:
    def __init__(self):
        self.graph = {}  # node -> list of (neighbour, cost)
        self.places = {}  # "exit", "base", "station", "asset", "door" and "barrier" -> nodes
        self.closed = set()  # doors and barriers that are closed now
        self.assets = {}  # node -> value of the asset, until somebody steals it

    def add_edge(self, a, b, cost):
        """Add a corridor, which can be used in both directions."""
        self.graph.setdefault(a, []).append((b, cost))
        self.graph.setdefault(b, []).append((a, cost))

    def neighbors(self, node):
        """Neighbours that are not closed, with the cost of going there."""
        return [(m, cost) for m, cost in self.graph[node] if m not in self.closed]

    def path_cost(self, path):
        return sum(dict(self.graph[a])[b] for a, b in zip(path, path[1:]))

    def distance(self, a, b):
        """Manhattan distance."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def sees(self, a, b, vision):
        """If b is seen from a: close enough, in a straight line and with nothing in between."""
        (x0, y0), (x1, y1) = sorted((a, b))
        if self.distance(a, b) > vision or (x0 != x1 and y0 != y1):
            return False
        line = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
        return all(n in self.graph and n not in self.closed for n in line[1:-1])

    def toggle(self, node, occupied):
        """Close a door or barrier, or open it if it is closed.

        It does not close if somebody is there or would be left without a way to an exit.
        """
        if node in self.closed:
            self.closed.remove(node)
        elif node not in occupied:
            self.closed.add(node)
            if not all(bfs(self, agent, self.places["exit"])[0] for agent in occupied):
                self.closed.remove(node)
