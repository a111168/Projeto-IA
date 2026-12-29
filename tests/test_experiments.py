from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omniguard.simulation import Metrics
from experiments.compare import _summarize


def _metrics(*, captured: int, capture_time: float | None, stranded: int, expanded: int = 0, searches: int = 0
) -> Metrics:
    return Metrics(
        ticks=10,
        num_drones=2,
        num_intruders=1,
        captured=captured,
        escaped=1 - captured,
        mean_capture_time=capture_time,
        stolen_value=0.0,
        operational_cost=1.0,
        energy_used=0.0,
        stranded_drones=stranded,
        nodes_expanded=expanded,
        searches=searches,
    )


class TestExperimentSummary(unittest.TestCase):
    def test_no_captures_has_no_capture_time(self) -> None:
        result = _summarize([_metrics(captured=0, capture_time=None, stranded=1)], 1.0)
        self.assertIsNone(result["time"])

    def test_stranded_drones_is_averaged_per_run(self) -> None:
        result = _summarize(
            [
                _metrics(captured=1, capture_time=8.0, stranded=0),
                _metrics(captured=0, capture_time=None, stranded=2),
            ],
            2.0,
        )
        self.assertEqual(result["stranded"], 1.0)

    def test_expanded_nodes_are_averaged_per_search(self) -> None:
        result = _summarize(
            [
                _metrics(captured=0, capture_time=None, stranded=0, expanded=30, searches=2),
                _metrics(captured=0, capture_time=None, stranded=0, expanded=30, searches=4),
            ],
            2.0,
        )
        self.assertEqual(result["expanded"], 10.0)


if __name__ == "__main__":
    unittest.main()