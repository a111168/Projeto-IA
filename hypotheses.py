"""Tests the four hypotheses of the report, always with the same missions.

1. More drones capture more.
2. Cooperation reduces the operating cost.
3. Coordination adds more when there are more drones.
4. Drones that adapt to the changes of the building capture more.

    python3 hypotheses.py --level hard

Cooperation is measured against the independent strategy, which predicts the same routes
but where each drone decides by itself. Adaptation is measured against the same cooperative
strategy, planning as if nothing had closed. The direct pursuit is there for reference.
It saves three tables in results/: every mission, the averages and the tests.
"""

import argparse
from multiprocessing import Pool

from compare import estimate, save
from omniguard.scenario import LEVELS
from omniguard.simulation import Simulation
from omniguard.strategies import (cooperative_interception, direct_pursuit,
                                  independent_interception)

FIRST_SEED = 10000  # these missions were not used to tune the strategy
FLEET = ("scout", "heavy", "scout", "heavy")  # with n drones, the first n of these
STRATEGIES = {
    "direct": (direct_pursuit, "on"),
    "independent": (independent_interception, "on"),
    "cooperative": (cooperative_interception, "on"),
    "unadapted": (cooperative_interception, "off"),
}


def mission(level, seed, strategy, drones):
    """Results of one mission, as a line of the table."""
    function, adaptation = STRATEGIES[strategy]
    r = Simulation(level, seed, function, drones=FLEET[:drones], adaptation=adaptation).run()
    capture = 100 * r["captured"] / r["intruders"]
    return {"strategy": strategy, "drones": drones, "seed": seed,
            "capture": capture, "cost": r["cost"], "stolen": r["stolen"],
            "captured": r["captured"], "capture_time": r["capture_time"]}


def minus(first, second):
    """Difference in each mission."""
    return [a - b for a, b in zip(first, second)]


def verdict(value, margin):
    """All the tests expect a positive difference."""
    if abs(value) <= margin:
        return "inconclusiva"
    return "confirmada" if value > 0 else "refutada"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=LEVELS, default="hard")
    parser.add_argument("--runs", type=int, default=300)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("a margem de erro precisa de pelo menos 2 missões")

    seeds = range(FIRST_SEED, FIRST_SEED + args.runs)
    jobs = [(args.level, seed, s, n) for s in STRATEGIES for n in (1, 2, 3, 4) for seed in seeds]
    with Pool() as pool:  # several missions at the same time, one per processor
        missions = pool.starmap(mission, jobs)
    save(f"{args.level}_missions", missions)

    def get(key, strategy, drones):
        """One value per mission, always in the order of the seeds."""
        return [m[key] for m in missions if (m["strategy"], m["drones"]) == (strategy, drones)]

    averages = []
    print(f"{args.level}, {args.runs} missões\n")
    print("estratégia   drones  captura         custo          tempo")
    for s in STRATEGIES:
        for n in (1, 2, 3, 4):
            capture, capture_margin = estimate(get("capture", s, n))
            cost, cost_margin = estimate(get("cost", s, n))
            time = sum(get("capture_time", s, n)) / max(1, sum(get("captured", s, n)))
            averages.append({"strategy": s, "drones": n, "capture": capture, "cost": cost,
                             "time": time,  # per capture
                             "capture_margin": capture_margin, "cost_margin": cost_margin})
            print(f"{s:12}{n:7}  {capture:5.1f}% ± {capture_margin:4.1f}"
                  f"  {cost:6.1f} ± {cost_margin:4.1f}  {time:5.1f}")
    save(f"{args.level}_averages", averages)

    # what coordination adds to the capture with n drones
    gain = {n: minus(get("capture", "cooperative", n), get("capture", "independent", n))
            for n in (2, 3, 4)}
    differences = {}
    for n in (2, 3, 4):
        differences[f"H1: captura com {n} drones - com {n - 1}"] = minus(
            get("capture", "cooperative", n), get("capture", "cooperative", n - 1))
    for n in (2, 3, 4):
        differences[f"H2: custo independent - cooperative, {n} drones"] = minus(
            get("cost", "independent", n), get("cost", "cooperative", n))
    for n in (2, 3, 4):
        differences[f"H3: captura cooperative - independent, {n} drones"] = gain[n]
    differences["H3: esse ganho com 4 drones - com 2"] = minus(gain[4], gain[2])
    for n in (2, 3, 4):
        differences[f"H4: captura cooperative - unadapted, {n} drones"] = minus(
            get("capture", "cooperative", n), get("capture", "unadapted", n))

    tests = []
    print()
    for name, values in differences.items():
        value, margin = estimate(values)
        tests.append({"test": name, "difference": value, "margin": margin,
                      "result": verdict(value, margin)})
        print(f"{name:52}{value:+6.1f} ± {margin:4.1f}  {verdict(value, margin)}")
    save(f"{args.level}_tests", tests)


if __name__ == "__main__":
    main()
