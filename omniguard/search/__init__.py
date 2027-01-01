"""Finding a route is a search problem:

- state: the node where the agent is; initial state: `start`;
- goal test: the node is one of the `goals`;
- operators: go through a corridor to a neighbour that is not closed;
- path cost: sum of the costs of the corridors.

The four algorithms are called in the same way, and also count the nodes they expand:

    path, cost, expanded = search(building, start, goals, heuristic)

The path is empty if there is no way. Hill climbing is a local search: the drones
use it to share the targets, not to find routes.
"""

from .astar import astar
from .bfs import bfs
from .dfs import dfs
from .greedy import greedy
from .heuristics import manhattan, one_step_lookahead, static_distance
from .hill_climbing import hill_climbing

SEARCHES = [bfs, dfs, greedy, astar]
HEURISTICS = [manhattan, one_step_lookahead, static_distance]
