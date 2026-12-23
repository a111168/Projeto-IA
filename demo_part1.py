"""Demo script for Part 1 — Dynamic Building Graph, Scenarios, and Runtime Events.

Run with:
    python3 demo_part1.py
    python3 demo_part1.py --difficulty hard --ticks 30 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from omniguard.environment import (
    AssetDistribution,
    Difficulty,
    ScenarioGenerator,
    format_graph_summary,
    render_ascii_map,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniGuard Part 1 Environment Demo")
    parser.add_argument(
        "--difficulty",
        choices=[d.value for d in Difficulty],
        default=Difficulty.MEDIUM.value,
        help="Scenario difficulty preset",
    )
    parser.add_argument(
        "--distribution",
        choices=[a.value for a in AssetDistribution],
        default=AssetDistribution.CORE.value,
        help="Geographic distribution of valuable assets",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--ticks", type=int, default=25, help="Dynamic ticks to simulate")
    args = parser.parse_args()

    scenario = ScenarioGenerator.from_difficulty(
        Difficulty(args.difficulty),
        seed=args.seed,
        asset_distribution=AssetDistribution(args.distribution),
    )
    graph = scenario.graph
    manager = scenario.create_dynamic_manager()

    sample_drone_pos = graph.drone_bases()[0].id
    sample_intruder_pos = graph.assets()[0].id
    evac_path = graph.shortest_evacuation_path(sample_intruder_pos)

    print("=== ESTADO INICIAL ===")
    print(format_graph_summary(graph))
    print()
    print(
        render_ascii_map(
            graph,
            drone_positions={"D1": sample_drone_pos},
            intruder_positions={"I1": sample_intruder_pos},
            highlight_path=evac_path,
        )
    )

    print(f"\n=== A SIMULAR {args.ticks} TICKS DINAMICOS ===")
    active_positions = [sample_drone_pos, sample_intruder_pos]
    for tick in range(1, args.ticks + 1):
        events = manager.step(tick=tick, active_positions=active_positions)
        applied = [e for e in events if e.applied]
        rejected = [e for e in events if not e.applied]
        if applied or rejected:
            print(f"[Tick {tick:02d}] aplicados={len(applied)}, rejeitados={len(rejected)}")
            for ev in applied:
                extra = f" {ev.details}" if ev.details else ""
                print(f"   + {ev.event_type.value:26s} -> {ev.target_id}{extra}")
            for ev in rejected:
                print(f"   ! REJEITADO {ev.event_type.value:18s} -> {ev.target_id} ({ev.reason})")

    evac_after = graph.shortest_evacuation_path(sample_intruder_pos)
    print("\n=== ESTADO FINAL ===")
    print(format_graph_summary(graph))
    print(f"Rota de evacuacao garantida a partir de {sample_intruder_pos}: {evac_after}")
    print("\nEstatisticas dinamicas:")
    for k, v in manager.summary_stats().items():
        print(f"  {k}: {v}")
    print()
    print(
        render_ascii_map(
            graph,
            drone_positions={"D1": sample_drone_pos},
            intruder_positions={"I1": sample_intruder_pos},
            highlight_path=evac_after,
            show_legend=False,
        )
    )


if __name__ == "__main__":
    main()
