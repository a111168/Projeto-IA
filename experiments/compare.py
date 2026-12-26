"""Baseline vs cooperative strategy on the same seeds.

python3 experiments/compare.py --difficulty hard --drones 2 --runs 50
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.coordination import OPTIMIZERS, CooperativeInterception
from omniguard.environment import Difficulty, ScenarioGenerator
from omniguard.simulation import Simulation, direct_pursuit


def evaluate(strategy, difficulty, seeds, num_drones=2, ticks=200) -> dict:
    types = tuple(("scout", "heavy")[i % 2] for i in range(num_drones))
    results, start = [], time.perf_counter()
    for seed in seeds:
        scenario = ScenarioGenerator.from_difficulty(difficulty, seed=seed).freeze_dynamics(ticks)
        results.append(Simulation(scenario, strategy, drone_types=types).run(ticks))
    n = len(results)
    intruders = sum(m.num_intruders for m in results)
    captured = sum(m.captured for m in results)
    return {
        "capture": captured / intruders,
        "time": sum((m.mean_capture_time or 0) * m.captured for m in results) / max(captured, 1),
        "stolen": sum(m.stolen_value for m in results) / n,
        "cost": sum(m.operational_cost for m in results) / n,
        "stranded": sum(m.stranded_drones for m in results),
        "seconds": (time.perf_counter() - start) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=[d.value for d in Difficulty], default="hard")
    parser.add_argument("--drones", type=int, default=2)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--first-seed", type=int, default=0)
    args = parser.parse_args()

    strategies = {"direct_pursuit": direct_pursuit}
    strategies.update({name: CooperativeInterception(name) for name in OPTIMIZERS})
    for name, strategy in strategies.items():
        r = evaluate(strategy, Difficulty(args.difficulty),
                     range(args.first_seed, args.first_seed + args.runs), args.drones)
        print(
            f"{args.difficulty:7s} drones={args.drones} {name:20s} capture={r['capture']:.2f} "
            f"time={r['time']:5.1f} stolen={r['stolen']:6.0f} cost={r['cost']:6.1f} "
            f"stranded={r['stranded']:3d} s/run={r['seconds']:.2f}", flush=True
        )


if __name__ == "__main__":
    main()
