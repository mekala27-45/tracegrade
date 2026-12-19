import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.flaky_cases import flaky_case_report  # noqa: E402

OUTCOMES = (
    [{"case": "stable", "passed": True}] * 3
    + [{"case": "broken", "passed": False}] * 2
    + [{"case": "flaky", "passed": True}, {"case": "flaky", "passed": False}]
    + [{"case": "once", "passed": True}]
)


class FlakyCaseTests(unittest.TestCase):
    def test_bands(self):
        report = flaky_case_report(OUTCOMES)
        self.assertEqual(report.cases, 4)
        self.assertEqual(report.runs, 8)
        self.assertEqual(report.flaky, (("flaky", 0.5),))
        self.assertEqual(report.always_failing, ("broken",))
        self.assertEqual(report.always_passing, 1)
        self.assertEqual(report.single_run, 1)

    def test_flaky_share_over_repeated(self):
        self.assertAlmostEqual(flaky_case_report(OUTCOMES).flaky_share, 1 / 3)

    def test_empty_cohort(self):
        report = flaky_case_report([])
        self.assertEqual(report.cases, 0)
        self.assertIsNone(report.flaky_share)

    def test_bad_outcome_rejected(self):
        with self.assertRaises(ValueError):
            flaky_case_report([{"case": "x"}])

    def test_markdown_counts(self):
        self.assertIn("Flaky: 1", flaky_case_report(OUTCOMES).to_markdown())


if __name__ == "__main__":
    unittest.main()
