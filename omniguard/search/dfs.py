"""Depth-first search (uninformed): procura_DFS of worksheet 3."""


def dfs(building, start, goals, heuristic=None):
    """Follows one branch to the end before trying the next. It ignores the heuristic."""
    visited = set()
    path = procura_DFS(building, start, goals, [], visited)
    expanded = len(visited) - 1 if path else len(visited)  # the goal is not expanded
    return path, building.path_cost(path), expanded


def procura_DFS(building, start, goals, path, visited):
    path.append(start)
    visited.add(start)

    if start in goals:
        return path
    for (adjacente, peso) in building.neighbors(start):
        if adjacente not in visited:
            resultado = procura_DFS(building, adjacente, goals, path, visited)
            if resultado:
                return resultado
    path.pop()  # se nao encontra remover o que está no caminho
    return []
