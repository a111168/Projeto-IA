"""Compare coordination and search choices on paired scenarios.

Examples:
    python3 experiments/compare.py --difficulty hard --runs 50
    python3 experiments/compare.py --search all --heuristic all --runs 10
    python3 experiments/compare.py --drones 3 --drone-type scout --intruders evasive
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.coordination import OPTIMIZERS, CooperativeInterception
from omniguard.environment import Difficulty, ScenarioGenerator
from omniguard.search import (
    OneStepLookaheadHeuristic,
    StaticDistanceHeuristic,
    astar,
    breadth_first,
    manhattan,
    uniform_cost,
)
from omniguard.simulation import Metrics, Simulation, direct_pursuit


HEURISTICS = {
    "manhattan": lambda: manhattan,
    "static": StaticDistanceHeuristic,
    "one-step": OneStepLookaheadHeuristic,
}


def _summarize(results: list[Metrics], elapsed: float) -> dict[str, float | None]:
    if not results:
        raise ValueError("At least one run is required")
    intruders = sum(result.num_intruders for result in results)
    captured = sum(result.captured for result in results)
    searches = sum(result.searches for result in results)
    return {
        "capture": captured / intruders if intruders else 0.0,
        "time": (
            sum((result.mean_capture_time or 0.0) * result.captured for result in results)
            / captured
            if captured
            else None
        ),
        "stolen": sum(result.stolen_value for result in results) / len(results),
        "cost": sum(result.operational_cost for result in results) / len(results),
        "stranded": sum(result.stranded_drones for result in results) / len(results),
        "expanded": (
            sum(result.nodes_expanded for result in results) / searches if searches else 0.0
        ),
        "seconds": elapsed / len(results),
    }


def evaluate(
    strategy,
    difficulty: Difficulty,
    seeds,
    num_drones: int = 2,
    ticks: int = 200,
    *,
    search: str = "astar",
    heuristic: str = "manhattan",
    intruder_profiles: tuple[str, ...] = ("opportunist", "evasive"),
    drone_type: str = "mixed",
) -> dict[str, float | None]:
    if num_drones < 1 or ticks < 1:
        raise ValueError("num_drones and ticks must be positive")
    if drone_type not in ("mixed", "scout", "heavy"):
        raise ValueError(f"Unknown drone type: {drone_type}")
    if search not in ("bfs", "ucs", "astar"):
        raise ValueError(f"Unknown search algorithm: {search}")
    if heuristic not in HEURISTICS:
        raise ValueError(f"Unknown heuristic: {heuristic}")

    drone_types = (
        tuple(("scout", "heavy")[i % 2] for i in range(num_drones))
        if drone_type == "mixed"
        else (drone_type,) * num_drones
    )
    results: list[Metrics] = []
    started = time.perf_counter()
    for seed in seeds:
        scenario = ScenarioGenerator.from_difficulty(difficulty, seed=seed).freeze_dynamics(ticks)
        heuristic_factory = HEURISTICS[heuristic]()
        if search == "bfs":
            search_algorithm = breadth_first
        elif search == "ucs":
            search_algorithm = uniform_cost
        else:
            search_algorithm = lambda problem: astar(problem, heuristic_factory)
        results.append(
            Simulation(
                scenario,
                strategy,
                heuristic=heuristic_factory,
                drone_types=drone_types,
                intruder_profiles=intruder_profiles,
                search_algorithm=search_algorithm,
            ).run(ticks)
        )
    return _summarize(results, time.perf_counter() - started)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=[d.value for d in Difficulty], default="hard")
    parser.add_argument("--drones", type=int, default=2)
    parser.add_argument("--drone-type", choices=["mixed", "scout", "heavy"], default="mixed")
    parser.add_argument("--intruders", choices=["both", "opportunist", "evasive"], default="both")
    parser.add_argument(
        "--search",
        choices=["bfs", "ucs", "astar", "all"],
        default="astar",
        help="Drone route search; intruder route planning remains A*",
    )
    parser.add_argument(
        "--heuristic",
        choices=[*HEURISTICS, "all"],
        default="manhattan",
        help="Used by A*; --heuristic all compares all three heuristics",
    )
    parser.add_argument("--cost-weight", type=float, default=0.01)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--ticks", type=int, default=200)
    parser.add_argument("--first-seed", type=int, default=0)
    args = parser.parse_args()

    if args.drones < 1 or args.runs < 1 or args.ticks < 1:
        parser.error("--drones, --runs and --ticks must be positive")
    if args.cost_weight < 0:
        parser.error("--cost-weight must not be negative")

    profiles = (
        ("opportunist", "evasive")
        if args.intruders == "both"
        else (args.intruders,)
    )
    search_names = ["bfs", "ucs", "astar"] if args.search == "all" else [args.search]
    strategies = {"direct_pursuit": direct_pursuit}
    strategies.update({
        name: CooperativeInterception(
            name,
            operational_cost_weight=args.cost_weight,
        )
        for name in OPTIMIZERS
    })

    for search_name in search_names:
        if search_name != "astar":
            heuristic_names = [None]
        elif args.heuristic == "all":
            heuristic_names = list(HEURISTICS)
        else:
            heuristic_names = [args.heuristic]
        for heuristic_name in heuristic_names:
            for name, strategy in strategies.items():
                results = evaluate(
                    strategy,
                    Difficulty(args.difficulty),
                    range(args.first_seed, args.first_seed + args.runs),
                    args.drones,
                    args.ticks,
                    search=search_name,
                    heuristic=heuristic_name or "manhattan",
                    intruder_profiles=profiles,
                    drone_type=args.drone_type,
                )
                capture_time = (
                    f"{results['time']:.1f}" if results["time"] is not None else "n/a"
                )
                heuristic_label = heuristic_name or "n/a"
                print(
                    f"{args.difficulty:7s} drones={args.drones} fleet={args.drone_type:6s} "
                    f"intruders={args.intruders:10s} search={search_name}/{heuristic_label:8s} "
                    f"cost-weight={args.cost_weight:.3f} "
                    f"{name:20s} capture={results['capture']:.2f} "
                    f"time={capture_time:>5s} stolen={results['stolen']:6.0f} "
                    f"cost={results['cost']:6.1f} stranded/run={results['stranded']:4.2f} "
                    f"expanded/search={results['expanded']:5.1f} "
                    f"s/run={results['seconds']:.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()