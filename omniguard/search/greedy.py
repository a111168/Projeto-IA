"""Greedy search (informed): greedy of worksheet 3."""

from .path import rebuild


def greedy(building, start, goals, heuristic):
    """Goes first to the node that seems closest to a goal: f(n) = h(n)."""
    # open_list é uma lista de nodos visitados, mas com vizinhos que ainda não
    # foram todos visitados, começa com o start
    # closed_list é uma lista de nodos visitados e todos os seus vizinhos
    # também já o foram
    open_list = {start}
    closed_list = set()

    # h guarda a heuristica de cada nodo
    h = {start: heuristic(building, start, goals)}

    # parents é um dicionário que mantém o antecessor de um nodo
    parents = {start: None}

    while len(open_list) > 0:
        # encontrar nodo com a menor heuristica (nos empates, o de menor posição)
        n = min(open_list, key=lambda v: (h[v], v))

        # se o nodo corrente é um destino, reconstruir o caminho até ao start
        if n in goals:
            path = rebuild(parents, n)
            return path, building.path_cost(path), len(closed_list)

        # para todos os vizinhos do nodo corrente
        for (m, weight) in building.neighbors(n):
            # se não está na open nem na closed list, adicioná-lo à open_list
            # e marcar o antecessor
            if m not in open_list and m not in closed_list:
                open_list.add(m)
                parents[m] = n
                h[m] = heuristic(building, m, goals)

        # remover n da open_list e adicioná-lo à closed_list porque todos os
        # seus vizinhos foram inspecionados
        open_list.remove(n)
        closed_list.add(n)

    return [], 0, len(closed_list)
