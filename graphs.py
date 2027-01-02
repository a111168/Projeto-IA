"""Draws every table of results/ in an image with the same name.

    python3 graphs.py

It is the only script that needs a library: matplotlib.
"""

import csv
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt

from omniguard.scenario import LEVELS

# name, colour and marker of each strategy, the same in every image
STRATEGIES = {
    "direct": ("direta", "#00b894", "^"),
    "independent": ("independente", "#f47230", "s"),
    "cooperative": ("cooperativa", "#257de0", "o"),
}
GRAY = "#666666"

# what is written in the images, in the language of the report
MEASURES = {  # title and format of the numbers
    "capture": ("Intrusos apanhados (%)", ".1f"),
    "cost": ("Custo por missão", ".0f"),
    "time": ("Ticks até apanhar", ".1f"),
    "stolen": ("Valor roubado por missão", ".0f"),
    "expanded": ("Nós por procura", ".1f"),
}
HYPOTHESES = {
    "H1": "H1. Mais drones apanham mais: pontos que cada drone acrescenta",
    "H2": "H2. Cooperar reduz o custo: quanto poupa face à independente",
    "H3": "H3. Cooperar ajuda mais com mais drones: pontos ganhos face à independente",
    "H4": "H4. Adaptar-se às mudanças ajuda: pontos ganhos face a não se adaptar",
}
NAMES = {
    "averages": "estratégias e número de drones", "tests": "hipóteses",
    "levels": "níveis de dificuldade", "searches": "algoritmos de procura",
    "heuristics": "heurísticas", "fleets": "frotas", "intruders": "perfis de intruso",
    "distributions": "distribuição dos bens", "dynamics": "mudanças do edifício",
    "adaptation": "adaptação às mudanças",
    "easy": "nível fácil", "medium": "nível médio", "hard": "nível difícil",
    "extreme": "nível extremo", "bfs": "BFS", "dfs": "DFS", "astar": "A*",
    "opportunist": "oportunista", "evasive": "evasivo",
    "spread": "espalhados", "clustered": "agrupados",
    "static": "parado", "triple": "triplo", "on": "com", "off": "sem",
}


def number(value, style):
    """Text of a number, with a comma."""
    return format(value, style).replace(".", ",")


def averages(rows):
    """Lines: how each strategy changes with more drones."""
    figure, panels = plt.subplots(1, 3, figsize=(8, 3.4), layout="constrained")
    places = {"capture": (-9, 7), "cost": (10, -13), "time": (-10, -13)}  # away from the lines
    for panel, (measure, place) in zip(panels, places.items()):
        title, style = MEASURES[measure]
        for strategy, (name, colour, marker) in STRATEGIES.items():
            lines = [r for r in rows if r["strategy"] == strategy]
            x = [int(r["drones"]) for r in lines]
            y = [float(r[measure]) for r in lines]
            margins = [float(r.get(f"{measure}_margin", 0)) for r in lines]  # the time has none
            panel.plot(x, y, color=colour, marker=marker, label=name)
            panel.fill_between(x, [v - m for v, m in zip(y, margins)],
                               [v + m for v, m in zip(y, margins)], color=colour, alpha=0.15, lw=0)
        for point in zip(x, y):  # only the numbers of the last strategy, which is ours
            panel.annotate(number(point[1], style), point, place, textcoords="offset points",
                           ha="center")
        panel.set_title(title)
        panel.set_xticks(x)
        panel.set_xlabel("drones")
        panel.margins(x=0.2, y=0.15)
        panel.grid(axis="y")
    figure.legend(*panel.get_legend_handles_labels(), loc="outside lower center", ncols=3,
                  title="Sombra: margem de erro (95%)")
    return figure


def tests(rows):
    """Points: the difference in each test. If its margin of error touches zero, nobody knows."""
    groups = [[r for r in rows if r["test"].startswith(h)] for h in HYPOTHESES]
    figure, panels = plt.subplots(len(groups), 1, figsize=(8, 6), layout="constrained",
                                  height_ratios=[len(group) for group in groups])
    for panel, title, group in zip(panels, HYPOTHESES.values(), groups):
        for y, r in enumerate(group):
            value, margin = float(r["difference"]), float(r["margin"])
            inside = "white" if r["result"] == "inconclusiva" else None
            panel.errorbar(value, y, xerr=margin, marker="o", color=STRATEGIES["cooperative"][1],
                           markerfacecolor=inside)
            panel.text(1.02, y, f"{number(value, '+.1f')} ± {number(margin, '.1f')}  {r['result']}",
                       transform=panel.get_yaxis_transform(), va="center")
        panel.axvline(0, color=GRAY, ls="--")
        panel.set_title(title, loc="left")
        panel.set_yticks(range(len(group)),
                         [r["test"].split(": ")[1].split(", ")[-1] for r in group])
        panel.set_ylim(len(group) - 0.5, -0.5)
        panel.spines["left"].set_visible(False)
        panel.grid(axis="x")
        panel.locator_params(axis="x", integer=True)
    figure.supxlabel("Traço: margem de erro (95%). Se tocar no zero, é inconclusiva.", fontsize=9)
    return figure


def study(rows):
    """Bars: the two strategies for each value that was compared."""
    values = list(dict.fromkeys(next(iter(r.values())) for r in rows))
    figure, panels = plt.subplots(2, 3, figsize=(8, 1.5 + 0.7 * len(values)), sharey=True,
                                  layout="constrained")
    for panel, (measure, (title, style)) in zip(panels.flat, MEASURES.items()):
        for i, strategy in enumerate(("direct", "cooperative")):
            name, colour, marker = STRATEGIES[strategy]
            lines = [r for r in rows if r["strategy"].startswith(strategy)]
            x = [float(r[measure]) for r in lines]
            margins = [float(r["margin"]) for r in lines] if measure == "capture" else None
            bars = panel.barh([v + 0.4 * i for v in range(len(values))], x, 0.36, color=colour,
                              xerr=margins, ecolor=GRAY, label=name)
            panel.bar_label(bars, [number(v, style) for v in x], padding=3)
        panel.set_title(title)
        panel.set_xticks([])
        panel.margins(x=0.2)
    labels = [" + ".join(NAMES.get(word, word) for word in v.split("+")) for v in values]
    panels[0, 0].set_yticks([v + 0.2 for v in range(len(values))], [fill(t, 18) for t in labels])
    panels[0, 0].invert_yaxis()
    panels[1, 2].axis("off")
    panels[1, 2].legend(*panels[0, 0].get_legend_handles_labels(), loc="center",
                        title="Traço: margem de erro (95%)")
    return figure


def main():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "text.color": "#191919", "axes.edgecolor": "#c2c2c2",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": GRAY, "ytick.color": GRAY, "axes.labelcolor": GRAY,
        "grid.color": "#e7e7e7", "legend.frameon": False, "savefig.dpi": 200,
    })
    for table in sorted(Path("results").glob("*.csv")):
        words = sorted(table.stem.split("_"), key=lambda word: word in LEVELS)  # the level is last
        if "missions" in words:
            continue  # one line for each mission: the averages already have them
        with open(table) as file:
            rows = list(csv.DictReader(file))
        figure = {"averages": averages, "tests": tests}.get(words[0], study)(rows)
        title = ", ".join(NAMES.get(word, word) for word in words)
        figure.suptitle(title.capitalize(), fontsize=11)
        figure.savefig(table.with_suffix(".png"))
        plt.close(figure)
        print(table.with_suffix(".png"))


if __name__ == "__main__":
    main()
