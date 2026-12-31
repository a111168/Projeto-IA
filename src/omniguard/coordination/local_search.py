"""Single-solution iterative improvement over drone assignments.

A solution is a tuple with one option index per drone. A neighbour changes the
option of exactly one drone. All functions maximise `score`.
"""

from __future__ import annotations

import math


def neighbours(solution: tuple[int, ...], options: int):
    """Yield (drone, new option, resulting solution)."""
    for i, current in enumerate(solution):
        for j in range(options):
            if j != current:
                yield i, j, solution[:i] + (j,) + solution[i + 1:]


def hill_climbing(score, start, options, rng):
    """Steepest ascent; stops at the first local maximum."""
    best = start
    while True:
        candidate = max((s for *_, s in neighbours(best, options)), key=score, default=best)
        if score(candidate) <= score(best) + 1e-12:
            return best
        best = candidate


def simulated_annealing(score, start, options, rng, steps=300, t0=0.3, cooling=0.98):
    """Accepts worse solutions, less and less often; returns the best one visited."""
    if not start or options < 2:
        return start
    current = best = start
    temperature = t0
    for _ in range(steps):
        i = rng.randrange(len(current))
        j = (current[i] + rng.randrange(1, options)) % options
        candidate = current[:i] + (j,) + current[i + 1:]
        delta = score(candidate) - score(current)
        if delta >= 0 or rng.random() < math.exp(delta / temperature):
            current = candidate
            best = max(best, current, key=score)
        temperature = max(temperature * cooling, 1e-4)
    return best


def tabu_search(score, start, options, rng, steps=30, tenure=7):
    """Best admissible neighbour each step; forbids undoing recent moves."""
    current = best = start
    tabu: dict[tuple[int, int], int] = {}  # (drone, option) -> last step it is forbidden
    for step in range(steps):
        allowed = [
            (i, candidate) for i, j, candidate in neighbours(current, options)
            if tabu.get((i, j), -1) < step or score(candidate) > score(best)  # aspiration
        ]
        if not allowed:
            break
        i, candidate = max(allowed, key=lambda move: score(move[1]))
        tabu[i, current[i]] = step + tenure
        current = candidate
        best = max(best, current, key=score)
    return best


OPTIMIZERS = {
    "hill_climbing": hill_climbing,
    "simulated_annealing": simulated_annealing,
    "tabu": tabu_search,
}
