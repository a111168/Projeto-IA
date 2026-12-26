"""Unit tests for Part 1 — BuildingGraph, DynamicEnvironmentManager, Scenarios & Visualization."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

# Ensure src/ is importable even without editable install
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from omniguard.environment import (
    Asset,
    AssetDistribution,
    BuildingGraph,
    Difficulty,
    DynamicConfig,
    DynamicEnvironmentManager,
    EventType,
    Node,
    NodeType,
    Scenario,
    ScenarioGenerator,
    ScheduledEvent,
    format_graph_summary,
    render_ascii_map,
)


def _make_diamond_graph() -> BuildingGraph:
    """Small deterministic graph with a loop plus one bridge corridor for invariant tests.

    Layout:
        E0 (0,0) --- D1 (1,0) --- A1 (2,0)
           |                         |
        B1 (0,1) --- C1 (1,1) --- CH1 (2,1) --- D2 (3,1) --- C2 (4,1)

    D1 and B1 lie on a cycle (closing one still leaves an alternate path).
    D2 is a cut-vertex for C2 (closing D2 isolates C2 from E0!).
    """
    g = BuildingGraph(name="Diamond Test Facility")
    g.add_node(Node("E0", NodeType.EXIT, (0.0, 0.0), zone="Z_W"))
    g.add_node(Node("D1", NodeType.DOOR, (1.0, 0.0), zone="Z_W", dynamic_volatility=0.8))
    g.add_node(
        Node(
            "A1",
            NodeType.ASSET,
            (2.0, 0.0),
            zone="Z_E",
            asset=Asset("A01", "Quantum Core", value=300.0, weight=2.0),
        )
    )
    g.add_node(Node("B1", NodeType.BARRIER, (0.0, 1.0), zone="Z_W", dynamic_volatility=0.7))
    g.add_node(Node("C1", NodeType.CORRIDOR, (1.0, 1.0), zone="Z_W"))
    g.add_node(Node("CH1", NodeType.CHARGING_STATION, (2.0, 1.0), zone="Z_E", charge_rate=25.0))
    g.add_node(Node("D2", NodeType.DOOR, (3.0, 1.0), zone="Z_E", dynamic_volatility=0.9))
    g.add_node(Node("C2", NodeType.CORRIDOR, (4.0, 1.0), zone="Z_E"))

    g.add_edge("E0", "D1", base_cost=1.0)
    g.add_edge("D1", "A1", base_cost=1.5)
    g.add_edge("E0", "B1", base_cost=1.0)
    g.add_edge("B1", "C1", base_cost=1.0)
    g.add_edge("C1", "CH1", base_cost=1.0)
    g.add_edge("A1", "CH1", base_cost=1.0)
    g.add_edge("CH1", "D2", base_cost=1.0)
    g.add_edge("D2", "C2", base_cost=2.0)
    g.topology_version = 0
    return g


class TestBuildingGraph(unittest.TestCase):
    def test_basic_structure_and_neighbors(self) -> None:
        g = _make_diamond_graph()
        self.assertEqual(len(g), 8)
        self.assertEqual(len(g.all_edges(unique_undirected=True)), 8)
        self.assertAlmostEqual(g.euclidean_distance("E0", "CH1"), math.hypot(2.0, 1.0))
        self.assertAlmostEqual(g.manhattan_distance("E0", "CH1"), 3.0)
        self.assertAlmostEqual(g.min_edge_cost(), 1.0)

        nbrs = dict(g.neighbors("D1"))
        self.assertEqual(set(nbrs.keys()), {"E0", "A1"})
        self.assertAlmostEqual(nbrs["A1"], 1.5)

        # Blocking D1 hides it from E0's traversable neighbors
        g.set_node_blocked("D1", True)
        self.assertNotIn("D1", dict(g.neighbors("E0")))
        self.assertIn("D1", dict(g.neighbors("E0", include_blocked=True)))

    def test_edge_congestion_and_blocking(self) -> None:
        g = _make_diamond_graph()
        g.set_edge_cost_multiplier("D1", "A1", 2.0)
        self.assertAlmostEqual(dict(g.neighbors("D1"))["A1"], 3.0)
        self.assertAlmostEqual(dict(g.neighbors("A1"))["D1"], 3.0)

        g.set_edge_blocked("D1", "A1", True)
        self.assertFalse(g.is_traversable("D1", "A1"))
        edge = g.get_edge("D1", "A1")
        assert edge is not None
        self.assertEqual(edge.effective_cost, math.inf)

    def test_asset_collection(self) -> None:
        g = _make_diamond_graph()
        self.assertEqual(len(g.assets(only_uncollected=True)), 1)
        collected = g.collect_asset("A1", "intruder_1")
        assert collected is not None
        self.assertTrue(collected.collected)
        self.assertEqual(collected.collected_by, "intruder_1")
        self.assertEqual(len(g.assets(only_uncollected=True)), 0)
        self.assertIsNone(g.collect_asset("A1", "intruder_2"))

    def test_evacuation_invariant_and_shortest_path(self) -> None:
        g = _make_diamond_graph()
        valid, reason = g.validate_evacuation_invariant(active_positions=["C2", "A1"])
        self.assertTrue(valid, reason)

        path = g.shortest_evacuation_path("A1")
        self.assertEqual(path, ["A1", "D1", "E0"])

        # Closing D1 forces detour through CH1 -> C1 -> B1 -> E0
        g.set_node_blocked("D1", True)
        valid, reason = g.validate_evacuation_invariant(active_positions=["C2", "A1"])
        self.assertTrue(valid, reason)
        detour = g.shortest_evacuation_path("A1")
        self.assertEqual(detour, ["A1", "CH1", "C1", "B1", "E0"])

        # Closing D2 isolates C2 -> invariant violated
        g.set_node_blocked("D2", True)
        valid, reason = g.validate_evacuation_invariant(active_positions=["C2"])
        self.assertFalse(valid)
        self.assertIn("trapped_agent_at:C2", reason)

    def test_clone_and_dict_round_trip(self) -> None:
        g = _make_diamond_graph()
        g.set_edge_cost_multiplier("C1", "CH1", 2.5)
        clone = g.clone()
        clone.set_node_blocked("D1", True)
        self.assertFalse(g.get_node("D1").is_blocked)

        reconstructed = BuildingGraph.from_dict(g.to_dict())
        self.assertEqual(reconstructed.to_dict(), g.to_dict())


class TestDynamicEnvironmentManager(unittest.TestCase):
    def test_rollback_on_invariant_violation_and_occupied_node(self) -> None:
        g = _make_diamond_graph()
        mgr = DynamicEnvironmentManager(g, config=DynamicConfig(strict_evacuation_invariant=True), seed=1)

        # Attempting to close D1 while an agent stands on D1 must be rejected
        ev_occ = mgr.apply_event(1, EventType.DOOR_CLOSED, "D1", active_positions=["D1"])
        self.assertFalse(ev_occ.applied)
        self.assertEqual(ev_occ.reason, "occupied_by_agent")
        self.assertFalse(g.get_node("D1").is_blocked)
        self.assertEqual(g.topology_version, 0)

        # Attempting to close cut-door D2 would isolate C2 -> must be rejected and rolled back
        ev_cut = mgr.apply_event(2, EventType.DOOR_CLOSED, "D2")
        self.assertFalse(ev_cut.applied)
        self.assertIn("evacuation_invariant_violation", ev_cut.reason)
        self.assertFalse(g.get_node("D2").is_blocked)
        self.assertEqual(g.topology_version, 0)

        # Closing cycle door D1 succeeds
        ev_ok = mgr.apply_event(3, EventType.DOOR_CLOSED, "D1", active_positions=["A1", "C2"])
        self.assertTrue(ev_ok.applied)
        self.assertTrue(g.get_node("D1").is_blocked)
        self.assertEqual(g.topology_version, 1)

        # Now activating B1 too would cut off A1/C1/CH1/C2 -> rejected and rolled back!
        ev_both = mgr.apply_event(4, EventType.BARRIER_ACTIVATED, "B1", active_positions=["A1"])
        self.assertFalse(ev_both.applied)
        self.assertIn("evacuation_invariant_violation", ev_both.reason)
        self.assertFalse(g.get_node("B1").is_blocked)
        self.assertEqual(g.topology_version, 1)

    def test_unblocking_surrounded_node_rejected_under_strict_invariant(self) -> None:
        # Graph: E0 -- D_outer -- D_inner (initially both blocked -> E0 still valid)
        # Unblocking D_inner while D_outer is blocked would create an isolated open node!
        g = BuildingGraph(name="Nested Door Test")
        g.add_node(Node("E0", NodeType.EXIT, (0.0, 0.0)))
        g.add_node(Node("D_outer", NodeType.DOOR, (1.0, 0.0), is_blocked=True))
        g.add_node(Node("D_inner", NodeType.DOOR, (2.0, 0.0), is_blocked=True))
        g.add_edge("E0", "D_outer", base_cost=1.0)
        g.add_edge("D_outer", "D_inner", base_cost=1.0)
        g.topology_version = 0

        mgr = DynamicEnvironmentManager(
            g, config=DynamicConfig(strict_evacuation_invariant=True), seed=1
        )
        ev = mgr.apply_event(1, EventType.DOOR_OPENED, "D_inner")
        self.assertFalse(ev.applied)
        self.assertIn("evacuation_invariant_violation", ev.reason)
        self.assertTrue(g.get_node("D_inner").is_blocked)
        self.assertEqual(g.topology_version, 0)

        # Opening D_outer first succeeds, then D_inner can safely open too
        self.assertTrue(mgr.apply_event(2, EventType.DOOR_OPENED, "D_outer").applied)
        self.assertTrue(mgr.apply_event(3, EventType.DOOR_OPENED, "D_inner").applied)
        self.assertTrue(g.validate_evacuation_invariant(strict_all_open_nodes=True)[0])

    def test_charging_station_min_available_guard(self) -> None:
        g = _make_diamond_graph()
        mgr = DynamicEnvironmentManager(
            g,
            config=DynamicConfig(min_available_charging_stations=1),
            seed=7,
        )
        # Only 1 charging station exists; disabling it must be rejected
        ev = mgr.apply_event(1, EventType.CHARGING_STATION_DISABLED, "CH1")
        self.assertFalse(ev.applied)
        self.assertEqual(ev.reason, "min_available_charging_stations_reached")
        self.assertTrue(g.get_node("CH1").can_recharge)

        # With min=0 it is allowed and can later recover
        mgr.config.min_available_charging_stations = 0
        ev_off = mgr.apply_event(2, EventType.CHARGING_STATION_DISABLED, "CH1")
        self.assertTrue(ev_off.applied)
        self.assertFalse(g.get_node("CH1").can_recharge)

        ev_on = mgr.apply_event(3, EventType.CHARGING_STATION_ENABLED, "CH1")
        self.assertTrue(ev_on.applied)
        self.assertTrue(g.get_node("CH1").can_recharge)

    def test_scheduled_events_and_intruder_spawn(self) -> None:
        g = _make_diamond_graph()
        scheduled = [
            ScheduledEvent(tick=2, event_type=EventType.DOOR_CLOSED, target_id="D1"),
            ScheduledEvent(
                tick=2,
                event_type=EventType.EDGE_CONGESTED,
                target_id="C1<->CH1",
                details={"multiplier": 3.0},
            ),
            ScheduledEvent(
                tick=5,
                event_type=EventType.NEW_INTRUDER_SPAWN,
                target_id="E0",
                details={"profile": "evasive"},
            ),
        ]
        # Disable stochastic events to test deterministic scheduled execution purely
        zero_stoch = DynamicConfig(
            door_toggle_prob=0.0,
            barrier_toggle_prob=0.0,
            charging_outage_prob=0.0,
            edge_congestion_prob=0.0,
            edge_block_prob=0.0,
            new_intruder_spawn_prob=0.0,
        )
        mgr = DynamicEnvironmentManager(g, config=zero_stoch, seed=10, scheduled_events=scheduled)

        events_t2 = mgr.step(tick=2, active_positions=["A1"])
        self.assertEqual(len(events_t2), 2)
        self.assertTrue(all(ev.applied for ev in events_t2))
        self.assertTrue(g.get_node("D1").is_blocked)
        edge = g.get_edge("C1", "CH1")
        assert edge is not None
        self.assertAlmostEqual(edge.cost_multiplier, 3.0)

        events_t5 = mgr.step(tick=5, active_positions=["A1"])
        self.assertEqual(len(events_t5), 1)
        self.assertEqual(events_t5[0].event_type, EventType.NEW_INTRUDER_SPAWN)
        self.assertEqual(events_t5[0].details["profile"], "evasive")
        self.assertEqual(mgr.summary_stats()["dynamic_intruders_spawned"], 1)


class TestScenariosAndVisualization(unittest.TestCase):
    def test_all_difficulties_and_100_tick_invariant_stress(self) -> None:
        for difficulty in Difficulty:
            with self.subTest(difficulty=difficulty.value):
                scenario = ScenarioGenerator.from_difficulty(difficulty, seed=123)
                g = scenario.graph

                # Initial structural assertions
                self.assertGreaterEqual(len(g.exits()), 2)
                self.assertGreaterEqual(len(g.drone_bases()), 1)
                self.assertGreaterEqual(len(g.assets(only_uncollected=True)), 4)
                self.assertGreaterEqual(len(g.charging_stations(only_available=True)), 2)
                self.assertGreaterEqual(len(g.doors()), 2)
                self.assertGreaterEqual(len(g.barriers()), 1)
                self.assertGreaterEqual(g.min_edge_cost(), 1.0)

                valid, reason = g.validate_evacuation_invariant(strict_all_open_nodes=True)
                self.assertTrue(valid, reason)

                # Run 100 dynamic ticks simulating active agents at bases and an asset
                active = [g.drone_bases()[0].id, g.assets()[0].id]
                mgr = scenario.create_dynamic_manager()
                for tick in range(1, 101):
                    mgr.step(tick=tick, active_positions=active)
                    ok, msg = g.validate_evacuation_invariant(
                        active_positions=active,
                        strict_all_open_nodes=True,
                    )
                    self.assertTrue(ok, f"Failed at tick {tick} ({difficulty.value}): {msg}")
                    # Verify shortest evacuation path exists for every active agent
                    for pos in active:
                        path = g.shortest_evacuation_path(pos)
                        self.assertIsNotNone(path)
                        assert path is not None
                        self.assertEqual(g.get_node(path[-1]).node_type, NodeType.EXIT)

                stats = mgr.summary_stats()
                self.assertGreater(stats["total_applied"], 0)

    def test_asset_distributions(self) -> None:
        for dist in AssetDistribution:
            with self.subTest(distribution=dist.value):
                sc = ScenarioGenerator.from_difficulty(
                    Difficulty.MEDIUM, seed=99, asset_distribution=dist
                )
                self.assertEqual(len(sc.graph.assets()), 7)
                valid, _ = sc.graph.validate_evacuation_invariant(strict_all_open_nodes=True)
                self.assertTrue(valid)

    def test_reproducibility_and_json_round_trip(self) -> None:
        sc1 = ScenarioGenerator.from_difficulty(Difficulty.MEDIUM, seed=2026)
        sc2 = ScenarioGenerator.from_difficulty(Difficulty.MEDIUM, seed=2026)
        self.assertEqual(sc1.graph.to_dict(), sc2.graph.to_dict())

        mgr1 = sc1.create_dynamic_manager()
        mgr2 = sc2.create_dynamic_manager()
        for t in range(1, 41):
            ev1 = mgr1.step(t)
            ev2 = mgr2.step(t)
            self.assertEqual([e.to_dict() for e in ev1], [e.to_dict() for e in ev2])
        self.assertEqual(sc1.graph.to_dict(), sc2.graph.to_dict())

        # JSON save / load
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = Path(tmpdir) / "scenario_medium.json"
            sc1.save_json(json_path)
            loaded = Scenario.load_json(json_path)
            self.assertEqual(loaded.to_dict(), sc1.to_dict())

    def test_frozen_dynamics_do_not_depend_on_agents(self) -> None:
        base = ScenarioGenerator.from_difficulty(Difficulty.HARD, seed=1)
        frozen = base.freeze_dynamics(100)

        def attempts(occupy_door: bool):
            sc = frozen.clone()
            manager = sc.create_dynamic_manager()
            held = [sc.graph.doors()[0].id] if occupy_door else []
            return [
                [(e.event_type, e.target_id) for e in manager.step(t, held)]
                for t in range(1, 101)
            ]

        self.assertEqual(attempts(False), attempts(True))
        self.assertTrue(frozen.scheduled_events)
        self.assertEqual(base.scheduled_events, [])

    def test_ascii_visualization_and_summary(self) -> None:
        sc = ScenarioGenerator.from_difficulty(Difficulty.EASY, seed=7)
        base_id = sc.graph.drone_bases()[0].id
        asset_id = sc.graph.assets()[0].id
        evac_path = sc.graph.shortest_evacuation_path(asset_id)

        rendered = render_ascii_map(
            sc.graph,
            drone_positions={"D1": base_id},
            intruder_positions={"I1": asset_id},
            highlight_path=evac_path,
        )
        self.assertIn("R", rendered)
        self.assertIn("I", rendered)
        self.assertIn("E", rendered)

        summary = format_graph_summary(sc.graph)
        self.assertIn("Invariante de Evacuacao: OK", summary)


if __name__ == "__main__":
    unittest.main()
