from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.environment import (
    Asset, AssetDistribution, BuildingGraph, Difficulty, DynamicConfig, DynamicEnvironmentManager,
    DynamicEvent, EventType, Node, NodeType, format_graph_summary, generate_scenario,
    render_ascii_map,
)


def _small_building() -> BuildingGraph:
    """A loop plus one branch.

        E0 (0,0) --- D1 (1,0) --- A1 (2,0)
           |                         |
        B1 (0,1) --- C1 (1,1) --- CH1 (2,1) --- D2 (3,1) --- C2 (4,1)

    D1 and B1 are on the loop: one of them may close. D2 is the only way to C2.
    """
    g = BuildingGraph()
    for node in (
        Node("E0", NodeType.EXIT, (0.0, 0.0)),
        Node("D1", NodeType.DOOR, (1.0, 0.0)),
        Node("A1", NodeType.ASSET, (2.0, 0.0), asset=Asset(300.0, weight=2.0)),
        Node("B1", NodeType.BARRIER, (0.0, 1.0)),
        Node("C1", NodeType.CORRIDOR, (1.0, 1.0)),
        Node("CH1", NodeType.CHARGING_STATION, (2.0, 1.0)),
        Node("D2", NodeType.DOOR, (3.0, 1.0)),
        Node("C2", NodeType.CORRIDOR, (4.0, 1.0)),
    ):
        g.add_node(node)
    for u, v, cost in (
        ("E0", "D1", 1.0), ("D1", "A1", 1.5), ("E0", "B1", 1.0), ("B1", "C1", 1.0),
        ("C1", "CH1", 1.0), ("A1", "CH1", 1.0), ("CH1", "D2", 1.0), ("D2", "C2", 2.0),
    ):
        g.add_edge(u, v, cost)
    return g


class TestBuildingGraph(unittest.TestCase):
    def test_neighbours_hide_what_is_closed(self) -> None:
        g = _small_building()
        self.assertEqual(g.manhattan_distance("E0", "CH1"), 3.0)
        self.assertEqual(g.neighbors("D1"), [("E0", 1.0), ("A1", 1.5)])
        g.get_node("D1").is_blocked = True
        self.assertEqual(g.neighbors("E0"), [("B1", 1.0)])
        self.assertEqual(g.neighbors("D1"), [])

    def test_corridors_are_the_same_in_both_directions(self) -> None:
        g = _small_building()
        g.get_edge("D1", "A1").cost_multiplier = 2.0
        self.assertEqual(dict(g.neighbors("D1"))["A1"], 3.0)
        self.assertEqual(dict(g.neighbors("A1"))["D1"], 3.0)
        g.get_edge("A1", "D1").is_blocked = True
        self.assertNotIn("A1", dict(g.neighbors("D1")))
        self.assertEqual(g.get_edge("D1", "A1").effective_cost, math.inf)

    def test_no_corridor_is_cheaper_than_its_length(self) -> None:
        with self.assertRaises(ValueError):  # the heuristics would overestimate
            _small_building().add_edge("E0", "C2", 1.0)

    def test_evacuation(self) -> None:
        g = _small_building()
        self.assertTrue(g.evacuation_ok(["C2", "A1"]))
        g.get_node("D1").is_blocked = True  # there is another way
        self.assertTrue(g.evacuation_ok(["C2", "A1"]))
        g.get_node("D2").is_blocked = True  # C2 is trapped
        self.assertFalse(g.evacuation_ok())

    def test_clone_is_independent(self) -> None:
        g = _small_building()
        clone = g.clone()
        clone.get_node("D1").is_blocked = True
        clone.get_edge("C1", "CH1").cost_multiplier = 2.5
        self.assertFalse(g.get_node("D1").is_blocked)
        self.assertEqual(g.get_edge("C1", "CH1").cost_multiplier, 1.0)


class TestDynamicEnvironmentManager(unittest.TestCase):
    def test_unsafe_changes_are_undone(self) -> None:
        g = _small_building()
        manager = DynamicEnvironmentManager(g)

        def attempt(event_type, target, *occupied) -> str:
            return manager.apply_event(1, event_type, target, occupied).reason

        unsafe = "evacuation_invariant_violation"
        self.assertEqual(attempt(EventType.DOOR_CLOSED, "D1", "D1"), "occupied_by_agent")
        self.assertEqual(attempt(EventType.DOOR_CLOSED, "D2"), unsafe)  # would isolate C2
        self.assertEqual(attempt(EventType.DOOR_CLOSED, "D1", "A1", "C2"), "ok")
        self.assertEqual(attempt(EventType.DOOR_CLOSED, "D1"), "no_state_change")
        self.assertEqual(attempt(EventType.BARRIER_ACTIVATED, "B1", "A1"), unsafe)
        closed = [n.id for n in g.all_nodes() if n.is_blocked]
        self.assertEqual(closed, ["D1"])

    def test_door_behind_a_closed_door_cannot_open(self) -> None:
        g = BuildingGraph()
        g.add_node(Node("exit", NodeType.EXIT, (0.0, 0.0)))
        g.add_node(Node("outer", NodeType.DOOR, (1.0, 0.0), is_blocked=True))
        g.add_node(Node("inner", NodeType.DOOR, (2.0, 0.0), is_blocked=True))
        g.add_edge("exit", "outer")
        g.add_edge("outer", "inner")
        manager = DynamicEnvironmentManager(g)
        opened = [
            manager.apply_event(tick, EventType.DOOR_OPENED, door).applied
            for tick, door in enumerate(("inner", "outer", "inner"))
        ]
        self.assertEqual(opened, [False, True, True])

    def test_minimum_of_available_charging_stations(self) -> None:
        for minimum, expected in ((1, False), (0, True)):
            g = _small_building()
            config = DynamicConfig(min_available_charging_stations=minimum)
            manager = DynamicEnvironmentManager(g, config)
            event = manager.apply_event(1, EventType.CHARGING_STATION_DISABLED, "CH1")
            self.assertEqual(event.applied, expected)
            self.assertEqual(g.get_node("CH1").can_recharge, not expected)

    def test_scheduled_events_and_intruder_spawn(self) -> None:
        g = _small_building()
        config = DynamicConfig().without_random_events()
        manager = DynamicEnvironmentManager(g, config, scheduled_events=[
            DynamicEvent(2, EventType.DOOR_CLOSED, "D1"),
            DynamicEvent(2, EventType.EDGE_CONGESTED, "C1<->CH1"),
            DynamicEvent(5, EventType.NEW_INTRUDER_SPAWN, "E0", profile="evasive"),
        ])
        events = [event for tick in range(1, 7) for event in manager.step(tick, ["A1"])]
        self.assertEqual([(e.tick, e.applied) for e in events], [(2, True), (2, True), (5, True)])
        self.assertTrue(g.get_node("D1").is_blocked)
        self.assertEqual(g.get_edge("C1", "CH1").cost_multiplier, 2.0)
        self.assertEqual(events[-1].profile, "evasive")


class TestScenarios(unittest.TestCase):
    def test_everybody_can_evacuate_during_100_ticks(self) -> None:
        for difficulty in Difficulty:
            with self.subTest(difficulty.value):
                scenario = generate_scenario(difficulty, seed=123)
                g, manager = scenario.graph, scenario.create_dynamic_manager()
                self.assertGreaterEqual(len(g.exits()), 2)
                self.assertGreaterEqual(len(g.drone_bases()), 1)
                self.assertGreaterEqual(len(g.assets(only_uncollected=True)), 4)
                self.assertGreaterEqual(len(g.charging_stations(only_available=True)), 2)
                self.assertGreaterEqual(len(g.doors()), 2)
                self.assertGreaterEqual(len(g.barriers()), 1)
                self.assertTrue(g.evacuation_ok())
                agents = [g.drone_bases()[0].id, g.assets()[0].id]
                for tick in range(1, 101):
                    manager.step(tick, agents)
                    self.assertTrue(g.evacuation_ok(agents), f"tick {tick}")
                self.assertTrue(any(event.applied for event in manager.event_log))

    def test_asset_distributions(self) -> None:
        for distribution in AssetDistribution:
            with self.subTest(distribution.value):
                g = generate_scenario(Difficulty.MEDIUM, 99, distribution).graph
                self.assertEqual(len(g.assets()), 7)
                self.assertTrue(g.evacuation_ok())

    def test_same_seed_gives_the_same_scenario(self) -> None:
        def run():
            scenario = generate_scenario(Difficulty.MEDIUM, seed=2026)
            manager = scenario.create_dynamic_manager()
            for tick in range(1, 41):
                manager.step(tick)
            return scenario.graph.all_nodes(), scenario.graph.all_edges(), manager.event_log

        self.assertEqual(run(), run())

    def test_frozen_dynamics_do_not_depend_on_agents(self) -> None:
        base = generate_scenario(Difficulty.HARD, seed=1)
        frozen = base.freeze_dynamics(100)

        def attempts(occupied: list[str]):
            manager = frozen.clone().create_dynamic_manager()
            for tick in range(1, 101):
                manager.step(tick, occupied)
            return [(e.tick, e.event_type, e.target_id) for e in manager.event_log]

        self.assertEqual(attempts([]), attempts([base.graph.doors()[0].id]))
        self.assertTrue(frozen.scheduled_events)
        self.assertEqual(base.scheduled_events, [])

    def test_map_and_summary(self) -> None:
        g = _small_building()
        g.get_node("D2").is_blocked = True
        drawing = render_ascii_map(g, drones=["CH1"], intruders=["A1"], path=["C1"], legend=False)
        self.assertIn(" 0 | E D I     |", drawing)
        self.assertIn(" 1 | = * R x . |", drawing)
        self.assertIn("Invariante de Evacuacao: VIOLADO", format_graph_summary(g))


if __name__ == "__main__":
    unittest.main()
