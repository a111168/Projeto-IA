"""Breadth-first search (uninformed): procura_BFS of worksheet 3."""

from queue import Queue

from .path import rebuild


def bfs(building, start, goals, heuristic=None):
    """Finds the path with the fewest moves. It ignores the costs and the heuristic."""
    # definir nodos visitados para evitar ciclos
    visited = set()
    fila = Queue()

    # adicionar o nodo inicial à fila e aos visitados
    fila.put(start)
    visited.add(start)

    # garantir que o start node nao tem pais
    parent = dict()
    parent[start] = None

    expanded = 0
    path_found = False
    while not fila.empty() and not path_found:
        nodo_atual = fila.get()
        if nodo_atual in goals:
            path_found = True
        else:
            expanded += 1
            for (adjacente, peso) in building.neighbors(nodo_atual):
                if adjacente not in visited:
                    fila.put(adjacente)
                    parent[adjacente] = nodo_atual
                    visited.add(adjacente)

    # reconstruir o caminho
    path = []
    if path_found:
        path = rebuild(parent, nodo_atual)
    return path, building.path_cost(path), expanded
