"""Breadth-first search (uninformed): procura_BFS of worksheet 3."""

from queue import Queue

from .problem import SearchProblem, SearchResult, rebuild


def bfs(problem: SearchProblem) -> SearchResult:
    """Finds the path with the fewest moves, ignoring their costs."""
    # definir nodos visitados para evitar ciclos
    visited = set()
    fila = Queue()

    # adicionar o nodo inicial à fila e aos visitados
    fila.put(problem.start)
    visited.add(problem.start)

    # garantir que o start node nao tem pais
    parent = dict()
    parent[problem.start] = None

    expanded = 0
    path_found = False
    while not fila.empty() and not path_found:
        nodo_atual = fila.get()
        if nodo_atual in problem.goals:
            path_found = True
        else:
            expanded += 1
            for (adjacente, peso) in problem.successors(nodo_atual):
                if adjacente not in visited:
                    fila.put(adjacente)
                    parent[adjacente] = nodo_atual
                    visited.add(adjacente)

    # reconstruir o caminho
    if path_found:
        path = rebuild(parent, nodo_atual)
        return SearchResult(path, problem.path_cost(path), expanded)
    return SearchResult(expanded=expanded)
