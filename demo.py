"""Shows a mission in the terminal, tick by tick.

    python3 demo.py --level medium --seed 1 --strategy cooperative
"""

import argparse
import time

from omniguard.scenario import LEVELS
from omniguard.simulation import Simulation
from omniguard.strategies import cooperative_interception, direct_pursuit

STRATEGIES = {"direct": direct_pursuit, "cooperative": cooperative_interception}
SYMBOLS = {"exit": "S", "base": "B", "station": "+", "asset": "$", "door": "/", "barrier": "="}
LEGEND = """D drone    I intruso    S saída    B base    + recarga    $ bem
/ porta    = barreira   x fechado  # parede   - recarga desligada"""


def draw(sim):
    """The building as text, with one character per node."""
    cells = {node: "." for node in sim.building.graph}
    for kind, nodes in sim.building.places.items():
        for node in nodes:
            if kind != "asset" or node in sim.building.assets:  # the stolen ones disappear
                cells[node] = SYMBOLS[kind]
    for node in sim.building.closed:
        cells[node] = "x"
    for node in set(sim.building.places["station"]) - set(sim.stations()):
        cells[node] = "-"
    for intruder in sim.active():
        cells[intruder.node] = "I"
    for drone in sim.drones:
        cells[drone.node] = "D"
    side = range(max(x for x, y in cells) + 1)
    return "\n".join(" ".join(cells.get((x, y), "#") for x in side) for y in side)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=LEVELS, default="medium")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--strategy", choices=STRATEGIES, default="cooperative")
    parser.add_argument("--pause", type=float, default=0.4, help="segundos entre ticks")
    args = parser.parse_args()

    sim = Simulation(args.level, args.seed, STRATEGIES[args.strategy])
    while not sim.finished():
        sim.step()
        print("\033[H\033[J")  # clear the screen
        print(f"Tick {sim.tick}\n\n{draw(sim)}\n\n{LEGEND}\n")
        time.sleep(args.pause)
    r = sim.results()
    print(f"Capturados {r['captured']} de {r['intruders']} intrusos. "
          f"Roubado: {r['stolen']}. Custo: {r['cost']:.1f}.")


if __name__ == "__main__":
    main()
