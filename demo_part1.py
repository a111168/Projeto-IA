"""Environment demo: the building before and after some dynamic events.

    python3 demo_part1.py --difficulty hard --ticks 30 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from omniguard.environment import (
    AssetDistribution, Difficulty, format_graph_summary, generate_scenario, render_ascii_map,
)
from omniguard.search import SearchProblem, bfs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=[d.value for d in Difficulty], default="medium")
    parser.add_argument(
        "--distribution", choices=[a.value for a in AssetDistribution], default="core",
        help="where the assets are",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ticks", type=int, default=25)
    args = parser.parse_args()

    scenario = generate_scenario(
        Difficulty(args.difficulty), args.seed, AssetDistribution(args.distribution)
    )
    graph, manager = scenario.graph, scenario.create_dynamic_manager()
    drone, intruder = graph.drone_bases()[0].id, graph.assets()[0].id  # both stand still

    def show(title: str, legend: bool) -> None:
        path = bfs(SearchProblem(graph, intruder, [n.id for n in graph.exits()])).path
        print(f"=== {title} ===")
        print(format_graph_summary(graph))
        print(f"Rota de evacuacao a partir de {intruder}: {path}\n")
        print(render_ascii_map(graph, [drone], [intruder], path, legend))

    show("ESTADO INICIAL", legend=True)
    print(f"\n=== A SIMULAR {args.ticks} TICKS DINAMICOS ===")
    for tick in range(1, args.ticks + 1):
        for event in manager.step(tick, [drone, intruder]):
            outcome = "aplicado" if event.applied else f"rejeitado ({event.reason})"
            print(f"[Tick {tick:02d}] {event.event_type.value} -> {event.target_id}: {outcome}")
    applied = sum(event.applied for event in manager.event_log)
    print(f"Aplicados: {applied}, rejeitados: {len(manager.event_log) - applied}\n")
    show("ESTADO FINAL", legend=False)


if __name__ == "__main__":
    main()
