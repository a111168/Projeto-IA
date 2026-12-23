"""ASCII visualization and diagnostic summaries for BuildingGraph (Part 1)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

from .graph import BuildingGraph
from .models import Node, NodeType


LEGEND_LINES: tuple[str, ...] = (
    "Legenda:",
    "  . = Corredor         [espaco] = Parede",
    "  E = Saida/Evacuacao  B = Base de Drones",
    "  $ = Bem disponivel   v = Bem recolhido",
    "  + = Recarga ativa    - = Recarga indisponivel",
    "  D = Porta aberta     x = Porta fechada",
    "  = = Barreira inativa # = Barreira ativa",
    "  R = Drone            I = Intruso         * = Rota",
)


def _node_symbol(node: Node) -> str:
    if node.node_type == NodeType.EXIT:
        return "E"
    if node.node_type == NodeType.DRONE_BASE:
        return "B"
    if node.node_type == NodeType.ASSET:
        return "$" if node.has_uncollected_asset else "v"
    if node.node_type == NodeType.CHARGING_STATION:
        return "+" if node.can_recharge else "-"
    if node.node_type == NodeType.DOOR:
        return "x" if node.is_blocked else "D"
    if node.node_type == NodeType.BARRIER:
        return "#" if node.is_blocked else "="
    return "."


def render_ascii_map(
    graph: BuildingGraph,
    drone_positions: Mapping[str, str] | Iterable[str] | None = None,
    intruder_positions: Mapping[str, str] | Iterable[str] | None = None,
    highlight_path: Iterable[str] | None = None,
    show_legend: bool = True,
) -> str:
    """Render a 2D ASCII view of the building graph and optional agent overlays."""
    nodes = graph.all_nodes()
    if not nodes:
        return "(empty building graph)"

    xs = [int(round(n.pos[0])) for n in nodes]
    ys = [int(round(n.pos[1])) for n in nodes]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    coord_map: dict[tuple[int, int], Node] = {
        (int(round(n.pos[0])), int(round(n.pos[1]))): n for n in nodes
    }

    drone_nodes = (
        set(drone_positions.values())
        if isinstance(drone_positions, Mapping)
        else set(drone_positions or ())
    )
    intruder_nodes = (
        set(intruder_positions.values())
        if isinstance(intruder_positions, Mapping)
        else set(intruder_positions or ())
    )
    path_nodes = set(highlight_path or ())

    width = max_x - min_x + 1
    header = "    " + " ".join(f"{x % 10}" for x in range(min_x, max_x + 1))
    border = "   +" + "-" * (width * 2 + 1) + "+"
    lines: list[str] = [f"=== {graph.name} (v{graph.topology_version}) ===", header, border]

    for y in range(min_y, max_y + 1):
        row_cells: list[str] = []
        for x in range(min_x, max_x + 1):
            node = coord_map.get((x, y))
            if node is None:
                row_cells.append(" ")
                continue
            if node.id in drone_nodes and node.id in intruder_nodes:
                sym = "!"
            elif node.id in drone_nodes:
                sym = "R"
            elif node.id in intruder_nodes:
                sym = "I"
            elif node.id in path_nodes and node.node_type == NodeType.CORRIDOR:
                sym = "*"
            else:
                sym = _node_symbol(node)
            row_cells.append(sym)
        lines.append(f"{y:2d} | " + " ".join(row_cells) + " |")

    lines.append(border)
    if show_legend:
        lines.extend(LEGEND_LINES)
    return "\n".join(lines)


def format_graph_summary(graph: BuildingGraph) -> str:
    """Return a concise multi-line summary of the graph's topology and invariant status."""
    counts = Counter(n.node_type.value for n in graph.all_nodes())
    edges = graph.all_edges(unique_undirected=True)
    blocked_edges = sum(1 for e in edges if e.is_blocked)
    congested_edges = sum(1 for e in edges if not e.is_blocked and e.cost_multiplier > 1.0)
    open_doors = sum(1 for d in graph.doors() if not d.is_blocked)
    active_barriers = sum(1 for b in graph.barriers() if b.is_blocked)
    avail_stations = len(graph.charging_stations(only_available=True))
    total_stations = len(graph.charging_stations(only_available=False))
    uncollected = graph.assets(only_uncollected=True)
    total_asset_value = sum(a.asset.value for a in uncollected if a.asset is not None)
    valid, reason = graph.validate_evacuation_invariant(strict_all_open_nodes=True)

    lines = [
        f"Edificio: {graph.name}",
        f"  Nos totais: {len(graph)} | Arestas (nao-dir): {len(edges)} "
        f"(bloqueadas: {blocked_edges}, congestionadas: {congested_edges})",
        f"  Zonas: {', '.join(sorted(graph.zones().keys()))}",
        f"  Saidas: {counts.get('exit', 0)} | Bases Drone: {counts.get('drone_base', 0)} "
        f"| Corredores: {counts.get('corridor', 0)}",
        f"  Portas: {len(graph.doors())} (abertas: {open_doors}, fechadas: {len(graph.doors()) - open_doors})",
        f"  Barreiras: {len(graph.barriers())} (ativas: {active_barriers}, inativas: {len(graph.barriers()) - active_barriers})",
        f"  Estacoes de Recarga: {avail_stations}/{total_stations} disponiveis",
        f"  Bens por recolher: {len(uncollected)}/{len(graph.assets())} (valor total: {total_asset_value:.1f})",
        f"  Invariante de Evacuacao: {'OK' if valid else f'VIOLADO ({reason})'}",
        f"  Versao da Topologia: {graph.topology_version}",
    ]
    return "\n".join(lines)
