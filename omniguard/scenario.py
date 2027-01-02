"""Difficulty levels and random generation of the building."""

from .building import Building

# size: side of the building; exit to barrier: how many there are of each;
# change: chance of each door or station opening or closing in a tick
LEVELS = {
    "easy": {"size": 7, "exit": 2, "base": 4, "station": 2, "asset": 4,
             "door": 4, "barrier": 2, "intruders": 2, "change": 0.03},
    "medium": {"size": 11, "exit": 3, "base": 4, "station": 3, "asset": 7,
               "door": 8, "barrier": 5, "intruders": 3, "change": 0.06},
    "hard": {"size": 15, "exit": 4, "base": 4, "station": 4, "asset": 12,
             "door": 14, "barrier": 9, "intruders": 5, "change": 0.10},
    "extreme": {"size": 19, "exit": 4, "base": 4, "station": 5, "asset": 16,
                "door": 22, "barrier": 14, "intruders": 6, "change": 0.14},
}

DYNAMICS = {"static": 0, "normal": 1, "triple": 3}


def generate_building(level, rng, distribution="spread"):
    """Corridors between shelves, as in a warehouse, with everything else at random.

    The assets are "spread" through the building or "clustered" in one area.
    """
    building, size = Building(), level["size"]
    # the shelves are the cells with both coordinates odd, so all the corridors are connected
    cells = [(x, y) for y in range(size) for x in range(size) if x % 2 == 0 or y % 2 == 0]
    for x, y in cells:
        for m in ((x + 1, y), (x, y + 1)):
            if m in cells:
                building.add_edge((x, y), m, rng.choice([1, 1, 2]))

    border = [(x, y) for x, y in cells if x in (0, size - 1) or y in (0, size - 1)]
    building.places["exit"] = rng.sample(border, level["exit"])
    free = [n for n in cells if n not in building.places["exit"]]
    rng.shuffle(free)
    for kind in ("base", "station", "asset", "door", "barrier"):
        building.places[kind] = [free.pop() for _ in range(level[kind])]
    if distribution == "clustered":  # the same building, but the assets go around a free place
        center = free[0]
        free.sort(key=lambda n: building.distance(n, center))
        building.places["asset"] = free[:level["asset"]]
    building.assets = {n: rng.randint(100, 500) for n in building.places["asset"]}
    return building
