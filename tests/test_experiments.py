from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.compare import INFORMED, UNINFORMED, evaluate, summarize
from omniguard.environment import Difficulty
from omniguard.simulation import Metrics, direct_pursuit


def _metrics(captured: int, capture_time: float | None, stranded: int = 0,
             expanded: int = 0, searches: int = 1) -> Metrics:
    return Metrics(
        ticks=10, num_intruders=1, captured=captured, escaped=1 - captured,
        mean_capture_time=capture_time, stolen_value=0.0, operational_cost=1.0, energy_used=0.0,
        stranded_drones=stranded, nodes_expanded=expanded, searches=searches,
    )


class TestExperiments(unittest.TestCase):
    def test_no_captures_has_no_capture_time(self) -> None:
        self.assertIsNone(summarize([_metrics(0, None)])["time"])

    def test_averages(self) -> None:
        summary = summarize([
            _metrics(1, 8.0, stranded=0, expanded=30, searches=2),
            _metrics(0, None, stranded=2, expanded=30, searches=4),
        ])
        self.assertEqual(summary["capture"], 0.5)
        self.assertEqual(summary["time"], 8.0)
        self.assertEqual(summary["stranded"], 1.0)  # per run
        self.assertEqual(summary["expanded"], 10.0)  # per search

    def test_every_search_algorithm_can_guide_the_drones(self) -> None:
        for search in (*UNINFORMED, *INFORMED):
            with self.subTest(search):
                result = evaluate(direct_pursuit, Difficulty.EASY, range(3), search=search)
                self.assertTrue(0.0 <= result["capture"] <= 1.0)
                self.assertGreater(result["expanded"], 0.0)


if __name__ == "__main__":
    unittest.main()
