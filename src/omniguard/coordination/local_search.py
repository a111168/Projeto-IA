"""Single-solution iterative improvement over drone assignments.

A solution is a tuple with one option index per drone. A neighbour changes the
option of exactly one drone. All functions maximise `score`.
"""

from __future__ import annotations

import math
import random


def neighbours(solution: tuple[int, ...], options: int):
    for i, current in enumerate(solution):
        for j in range(options):
            if j != current:
                yield (i, current), solution[:i] + (j,) + solution[i + 1:]


def hill_climbing(score, start, options, rng=None):
    """Steepest ascent; stops at the first local maximum."""
    best, value = start, score(start)
    while True:
        candidate = max((s for _, s in neighbours(best, options)), key=score, default=best)
        if score(candidate) <= value + 1e-12:
            return best
        best, value = candidate, score(candidate)


def simulated_annealing(score, start, options, rng=None, steps=300, t0=0.3, cooling=0.98):
    """Geometric cooling; returns the best solution visited."""
    rng = rng or random.Random(0)
    current = best = start
    temperature = t0
    for _ in range(steps):
        if options < 2 or not current:
            break
        i = rng.randrange(len(current))
        j = (current[i] + rng.randrange(1, options)) % options
        candidate = current[:i] + (j,) + current[i + 1:]
        delta = score(candidate) - score(current)
        if delta >= 0 or rng.random() < math.exp(delta / temperature):
            current = candidate
            if score(current) > score(best):
                best = current
        temperature = max(temperature * cooling, 1e-4)
    return best


def tabu_search(score, start, options, rng=None, steps=30, tenure=7):
    """Best admissible neighbour each step; forbids undoing recent moves."""
    current = best = start
    tabu: dict[tuple[int, int], int] = {}  # (drone, option) -> expiry step
    for step in range(steps):
        allowed = []
        for (i, old), candidate in neighbours(current, options):
            is_tabu = tabu.get((i, candidate[i]), -1) >= step
            if not is_tabu or score(candidate) > score(best):  # aspiration
                allowed.append((score(candidate), (i, old), candidate))
        if not allowed:
            break
        _, move, current = max(allowed, key=lambda a: a[0])
        tabu[move] = step + tenure
        if score(current) > score(best):
            best = current
    return best


OPTIMIZERS = {
    "hill_climbing": hill_climbing,
    "simulated_annealing": simulated_annealing,
    "tabu": tabu_search,
}
