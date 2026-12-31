"""Compare coordination and search choices on paired scenarios.

Examples:
    python3 experiments/compare.py --difficulty hard --runs 50
    python3 experiments/compare.py --search all --heuristic all --runs 10
    python3 experiments/compare.py --drones 3 --drone-type scout --intruders evasive
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.coordination import OPTIMIZERS, CooperativeInterception
from omniguard.environment import Difficulty, generate_scenario
from omniguard.search import (
    StaticDistanceHeuristic, astar, bfs, dfs, greedy, manhattan, one_step_lookahead, ucs,
)
from omniguard.simulation import Metrics, Simulation, direct_pursuit

UNINFORMED = {"bfs": bfs, "dfs": dfs, "ucs": ucs}
INFORMED = {"greedy": greedy, "astar": astar}  # these need a heuristic
HEURISTICS = {  # each one is created again for every building
    "manhattan": lambda: manhattan,
    "static": StaticDistanceHeuristic,
    "one-step": lambda: one_step_lookahead,
}
FLEETS = {"mixed": ("scout", "heavy"), "scout": ("scout",), "heavy": ("heavy",)}
INTRUDERS = {
    "both": ("opportunist", "evasive"),
    "opportunist": ("opportunist",),
    "evasive": ("evasive",),
}


def summarize(results: list[Metrics]) -> dict[str, float | None]:
    """Times are averaged per capture, expansions per search and the rest per run."""
    captured = sum(r.captured for r in results)
    capture_time = sum(r.mean_capture_time * r.captured for r in results if r.captured)
    return {
        "capture": captured / sum(r.num_intruders for r in results),
        "time": capture_time / captured if captured else None,
        "stolen": sum(r.stolen_value for r in results) / len(results),
        "cost": sum(r.operational_cost for r in results) / len(results),
        "stranded": sum(r.stranded_drones for r in results) / len(results),
        "expanded": sum(r.nodes_expanded for r in results) / sum(r.searches for r in results),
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
    drone_type: str = "mixed",
    intruders: str = "both",
) -> dict[str, float | None]:
    """Run one configuration on every seed."""
    fleet = FLEETS[drone_type]
    drone_types = tuple(fleet[i % len(fleet)] for i in range(num_drones))
    results = []
    started = time.perf_counter()
    for seed in seeds:
        scenario = generate_scenario(difficulty, seed, intruder_profiles=INTRUDERS[intruders])
        scenario = scenario.freeze_dynamics(ticks)
        if search in INFORMED:
            algorithm = partial(INFORMED[search], heuristic=HEURISTICS[heuristic]())
        else:
            algorithm = UNINFORMED[search]
        results.append(Simulation(scenario, strategy, algorithm, drone_types).run(ticks))
    return {**summarize(results), "seconds": (time.perf_counter() - started) / len(results)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=[d.value for d in Difficulty], default="hard")
    parser.add_argument("--drones", type=int, default=2)
    parser.add_argument("--drone-type", choices=list(FLEETS), default="mixed")
    parser.add_argument("--intruders", choices=list(INTRUDERS), default="both")
    parser.add_argument(
        "--search", choices=[*UNINFORMED, *INFORMED, "all"], default="astar",
        help="route search of the drones; the intruders always use A*",
    )
    parser.add_argument(
        "--heuristic", choices=[*HEURISTICS, "all"], default="manhattan",
        help="used by greedy and A*",
    )
    parser.add_argument("--cost-weight", type=float, default=0.01)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--ticks", type=int, default=200)
    parser.add_argument("--first-seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.drones, args.runs, args.ticks) < 1 or args.cost_weight < 0:
        parser.error("--drones, --runs and --ticks must be positive, --cost-weight at least 0")

    searches = [*UNINFORMED, *INFORMED] if args.search == "all" else [args.search]
    heuristics = list(HEURISTICS) if args.heuristic == "all" else [args.heuristic]
    strategies = {"direct_pursuit": direct_pursuit}
    for name in OPTIMIZERS:
        strategies[name] = CooperativeInterception(name, cost_weight=args.cost_weight)

    print(
        f"{args.difficulty}, {args.runs} runs, {args.drones} drones ({args.drone_type}), "
        f"intruders: {args.intruders}, cost weight {args.cost_weight}"
    )
    print("search            strategy             capture  time stolen   cost "
          "stranded/run expanded/search s/run")
    for search in searches:
        for heuristic in heuristics if search in INFORMED else ["-"]:
            for name, strategy in strategies.items():
                r = evaluate(
                    strategy, Difficulty(args.difficulty),
                    range(args.first_seed, args.first_seed + args.runs), args.drones, args.ticks,
                    search=search, heuristic=heuristic,
                    drone_type=args.drone_type, intruders=args.intruders,
                )
                capture_time = "n/a" if r["time"] is None else f"{r['time']:.1f}"
                print(
                    f"{search + '/' + heuristic:17s} {name:20s} {r['capture']:7.2f} "
                    f"{capture_time:>5s} {r['stolen']:6.0f} {r['cost']:6.1f} "
                    f"{r['stranded']:12.2f} {r['expanded']:15.1f} {r['seconds']:5.2f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
