"""Run the baseline on several seeds: python3 demo_simulation.py --difficulty medium"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from omniguard.environment import Difficulty, ScenarioGenerator
from omniguard.simulation import Simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline: direct pursuit")
    parser.add_argument("--difficulty", choices=[d.value for d in Difficulty], default="medium")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--ticks", type=int, default=200)
    args = parser.parse_args()

    for seed in range(args.runs):
        scenario = ScenarioGenerator.from_difficulty(Difficulty(args.difficulty), seed=seed)
        m = Simulation(scenario.freeze_dynamics(args.ticks)).run(args.ticks)
        print(
            f"seed={seed:2d} ticks={m.ticks:3d} capturados={m.captured}/{m.num_intruders} "
            f"fugas={m.escaped} roubado={m.stolen_value:7.1f} "
            f"custo={m.operational_cost:7.1f} parados={m.stranded_drones}"
        )


if __name__ == "__main__":
    main()
