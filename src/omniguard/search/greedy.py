"""Greedy best-first search (informed): greedy of worksheet 3."""

from functools import cache

from .problem import SearchProblem, SearchResult, rebuild


def greedy(problem: SearchProblem, heuristic) -> SearchResult:
    """Goes first to the node that seems closest to a goal: fast, but not optimal."""
    if not problem.goals:
        return SearchResult()
    h = cache(heuristic(problem.graph, problem.goals))  # each value is computed only once

    # open_list é uma lista de nodos visitados, mas com vizinhos que ainda não
    # foram todos visitados, começa com o start
    # closed_list é uma lista de nodos visitados e todos os seus vizinhos
    # também já o foram
    open_list = {problem.start}
    closed_list = set()

    # parents é um dicionário que mantém o antecessor de um nodo
    parents = {problem.start: None}

    while len(open_list) > 0:
        # encontrar nodo com a menor heuristica (nos empates, o de menor nome)
        n = min(open_list, key=lambda v: (h(v), v))

        # se o nodo corrente é um destino, reconstruir o caminho até ao start
        if n in problem.goals:
            path = rebuild(parents, n)
            return SearchResult(path, problem.path_cost(path), len(closed_list))

        # para todos os vizinhos do nodo corrente
        for (m, weight) in problem.successors(n):
            # se não está na open nem na closed list, adicioná-lo à open_list
            # e marcar o antecessor
            if m not in open_list and m not in closed_list:
                open_list.add(m)
                parents[m] = n

        # remover n da open_list e adicioná-lo à closed_list porque todos os
        # seus vizinhos foram inspecionados
        open_list.remove(n)
        closed_list.add(n)

    return SearchResult(expanded=len(closed_list))
