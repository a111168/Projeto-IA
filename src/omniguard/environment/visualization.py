"""Text drawing and summary of the building, for the demos."""

from __future__ import annotations

from collections.abc import Iterable

from .graph import BuildingGraph
from .models import Node, NodeType

LEGEND = """Legenda:
  . = Corredor         [espaco] = Parede
  E = Saida/Evacuacao  B = Base de Drones
  $ = Bem disponivel   v = Bem recolhido
  + = Recarga ativa    - = Recarga indisponivel
  D = Porta aberta     x = Porta fechada
  = = Barreira inativa # = Barreira ativa
  R = Drone            I = Intruso         * = Rota
  ! = Drone e intruso"""


def _symbol(node: Node) -> str:
    return {
        NodeType.CORRIDOR: ".",
        NodeType.EXIT: "E",
        NodeType.DRONE_BASE: "B",
        NodeType.ASSET: "$" if node.has_uncollected_asset else "v",
        NodeType.CHARGING_STATION: "+" if node.is_available else "-",
        NodeType.DOOR: "x" if node.is_blocked else "D",
        NodeType.BARRIER: "#" if node.is_blocked else "=",
    }[node.node_type]


def render_ascii_map(
    graph: BuildingGraph,
    drones: Iterable[str] = (),
    intruders: Iterable[str] = (),
    path: Iterable[str] = (),
    legend: bool = True,
) -> str:
    """Draw the building; `drones`, `intruders` and `path` are node ids."""
    drones, intruders, path = set(drones), set(intruders), set(path)
    cells = {}
    for node in graph.all_nodes():
        symbol = _symbol(node)
        if node.id in path and symbol == ".":
            symbol = "*"
        if node.id in intruders:
            symbol = "I"
        if node.id in drones:
            symbol = "!" if node.id in intruders else "R"
        cells[int(node.pos[0]), int(node.pos[1])] = symbol

    width, height = max(x for x, _ in cells) + 1, max(y for _, y in cells) + 1
    border = "   +" + "-" * (width * 2 + 1) + "+"
    lines = [f"=== {graph.name} ===", "     " + " ".join(str(x % 10) for x in range(width)), border]
    for y in range(height):
        lines.append(f"{y:2d} | " + " ".join(cells.get((x, y), " ") for x in range(width)) + " |")
    return "\n".join([*lines, border] + ([LEGEND] if legend else []))


def format_graph_summary(graph: BuildingGraph) -> str:
    edges, doors, barriers = graph.all_edges(), graph.doors(), graph.barriers()
    closed, active = sum(d.is_blocked for d in doors), sum(b.is_blocked for b in barriers)
    left = graph.assets(only_uncollected=True)
    return "\n".join([
        f"Edificio: {graph.name}",
        f"  Nos totais: {len(graph.all_nodes())} | Arestas: {len(edges)} "
        f"(bloqueadas: {sum(e.is_blocked for e in edges)}, "
        f"congestionadas: {sum(e.cost_multiplier > 1.0 for e in edges)})",
        f"  Saidas: {len(graph.exits())} | Bases Drone: {len(graph.drone_bases())}",
        f"  Portas: {len(doors)} (fechadas: {closed})",
        f"  Barreiras: {len(barriers)} (ativas: {active})",
        f"  Estacoes de Recarga: {len(graph.charging_stations(only_available=True))}"
        f"/{len(graph.charging_stations())} disponiveis",
        f"  Bens por recolher: {len(left)}/{len(graph.assets())} "
        f"(valor total: {sum(n.asset.value for n in left):.1f})",
        f"  Invariante de Evacuacao: {'OK' if graph.evacuation_ok() else 'VIOLADO'}",
    ])
