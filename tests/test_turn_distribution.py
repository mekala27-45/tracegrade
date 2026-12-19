import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.turn_distribution import turn_distribution_report  # noqa: E402

TRACES = [
    {"id": "a", "turns": 3},
    {"id": "b", "turns": 4},
    {"id": "c", "turns": 5},
    {"id": "loop", "turns": 60},
]


class TurnDistributionTests(unittest.TestCase):
    def test_distribution_shape(self):
        report = turn_distribution_report(TRACES, budget=25)
        self.assertEqual(report.traces, 4)
        self.assertEqual(report.median_turns, 4.5)
        self.assertEqual(report.past_budget, ("loop",))
        self.assertEqual(report.longest[0], ("loop", 60))

    def test_past_budget_share(self):
        report = turn_distribution_report(TRACES, budget=25)
        self.assertAlmostEqual(report.past_budget_share, 0.25)

    def test_turn_list_counted(self):
        report = turn_distribution_report([{"id": "x", "turns": [1, 2, 3]}])
        self.assertEqual(report.median_turns, 3.0)

    def test_empty_cohort(self):
        report = turn_distribution_report([])
        self.assertEqual(report.traces, 0)
        self.assertIsNone(report.past_budget_share)

    def test_bad_budget_rejected(self):
        with self.assertRaises(ValueError):
            turn_distribution_report([], budget=0)


if __name__ == "__main__":
    unittest.main()
