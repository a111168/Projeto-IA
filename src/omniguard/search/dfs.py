"""Depth-first search (uninformed): procura_DFS of worksheet 3."""

from .problem import SearchProblem, SearchResult


def dfs(problem: SearchProblem) -> SearchResult:
    """Follows one branch to the end before trying the next: rarely finds a short path."""
    visited = set()
    path = procura_DFS(problem, problem.start, [], visited)
    if path is None:
        return SearchResult(expanded=len(visited))
    return SearchResult(path, problem.path_cost(path), len(visited) - 1)  # all but the goal


def procura_DFS(problem: SearchProblem, start: str, path: list, visited: set) -> list | None:
    path.append(start)
    visited.add(start)

    if start in problem.goals:
        return path
    for (adjacente, peso) in problem.successors(start):
        if adjacente not in visited:
            resultado = procura_DFS(problem, adjacente, path, visited)
            if resultado is not None:
                return resultado
    path.pop()  # se nao encontra remover o que está no caminho
    return None
