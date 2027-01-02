"""Compares the two strategies while one thing changes, always with the same missions.

    python3 compare.py levels
    python3 compare.py searches --level hard

The table is also saved in results/.
"""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

from omniguard.scenario import DYNAMICS, LEVELS
from omniguard.search import HEURISTICS, SEARCHES
from omniguard.simulation import Simulation
from omniguard.strategies import cooperative_interception, direct_pursuit

# argument of the simulation that each study changes and its values
STUDIES = {
    "levels": ("level", list(LEVELS)),
    "searches": ("search", SEARCHES),
    "heuristics": ("heuristic", HEURISTICS),
    "fleets": ("drones", [("scout",), ("heavy",), ("scout", "scout"), ("heavy", "heavy"),
                          ("scout", "heavy"), ("scout", "heavy") * 2]),
    "intruders": ("profiles", [("opportunist",), ("evasive",), ("opportunist", "evasive")]),
    "distributions": ("distribution", ["spread", "clustered"]),
    "dynamics": ("dynamics", list(DYNAMICS)),
    "adaptation": ("adaptation", ["on", "off"]),
}


def estimate(values):
    """Mean and its margin of error, with a confidence of 95%."""
    return mean(values), 1.96 * stdev(values) / len(values) ** 0.5


def save(name, rows):
    """Save a list of dictionaries with the same keys as a table in results/."""
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{name}.csv", "w", newline="") as file:
        table = csv.DictWriter(file, rows[0])
        table.writeheader()
        table.writerows(rows)


def evaluate(strategy, runs, options):
    """Results of one configuration in the missions with seeds 0, 1, 2..."""
    results = [Simulation(seed=seed, strategy=strategy, **options).run() for seed in range(runs)]
    total = {key: sum(r[key] for r in results) for key in results[0]}
    capture, margin = estimate([100 * r["captured"] / r["intruders"] for r in results])
    return {
        "capture": capture,
        "margin": margin,
        "time": total["capture_time"] / max(1, total["captured"]),  # per capture
        "stolen": total["stolen"] / runs,
        "cost": total["cost"] / runs,
        "expanded": total["expanded"] / total["searches"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--level", choices=LEVELS, default="medium")
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("a margem de erro precisa de pelo menos 2 missões")

    argument, values = STUDIES[args.study]
    rows = []
    print(f"{args.study}, {args.runs} missões por linha")
    print(f"{'':25}{'estratégia':26}captura         tempo  roubado   custo  nós/procura")
    for value in values:
        name = getattr(value, "__name__", value)  # the algorithms are functions
        name = name if isinstance(name, str) else "+".join(name)
        for strategy in (direct_pursuit, cooperative_interception):
            r = evaluate(strategy, args.runs, {"level": args.level, argument: value})
            rows.append({args.study: name, "strategy": strategy.__name__, **r})
            print(f"{name:25}{strategy.__name__:26}{r['capture']:5.1f}% ± {r['margin']:4.1f} "
                  f"{r['time']:6.1f} {r['stolen']:8.0f} {r['cost']:7.1f} {r['expanded']:12.1f}",
                  flush=True)
    save(args.study if args.study == "levels" else f"{args.study}_{args.level}", rows)


if __name__ == "__main__":
    main()
