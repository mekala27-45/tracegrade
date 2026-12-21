import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.outcome_mix import outcome_mix_report  # noqa: E402

TRACES = [
    {"outcome": "completed"},
    {"outcome": "completed"},
    {"outcome": "timed-out"},
    {"outcome": "failed"},
    {"outcome": "melted"},
]


class OutcomeMixTests(unittest.TestCase):
    def test_mix_counts(self):
        report = outcome_mix_report(TRACES)
        self.assertEqual(report.traces, 5)
        self.assertEqual(report.by_outcome["completed"], 2)
        self.assertEqual(report.by_outcome["timed_out"], 1)
        self.assertEqual(report.unknown_outcomes, ("melted",))

    def test_completion_rate(self):
        self.assertAlmostEqual(outcome_mix_report(TRACES).completion_rate, 0.4)

    def test_dominant_failure(self):
        report = outcome_mix_report(
            [{"outcome": "failed"}, {"outcome": "failed"},
             {"outcome": "completed"}])
        self.assertEqual(report.dominant_failure, "failed")

    def test_empty_cohort(self):
        report = outcome_mix_report([])
        self.assertEqual(report.traces, 0)
        self.assertIsNone(report.completion_rate)

    def test_markdown_counts(self):
        self.assertIn("Traces: 5", outcome_mix_report(TRACES).to_markdown())


if __name__ == "__main__":
    unittest.main()
