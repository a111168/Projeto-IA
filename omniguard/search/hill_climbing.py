"""Hill climbing: local search of worksheet 5."""


def hill_climbing(start, options, evaluate):
    """Moves to the best neighbour until none is better than the current solution.

    A solution is a list, here with the target of each drone. A neighbour changes
    one of its values for another option. The lower `evaluate` is, the better.
    """
    current = start
    while True:
        neighbours = [
            current[:i] + [option] + current[i + 1:]
            for i in range(len(current)) for option in options
        ]
        best = min(neighbours, key=evaluate)
        if evaluate(best) >= evaluate(current):
            return current
        current = best
