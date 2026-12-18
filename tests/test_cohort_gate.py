import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.cohort_gate import cohort_regression_gate  # noqa: E402


def cohort(*rows):
    return [{"id": case_id, "passed": passed, "accuracy": acc}
            for case_id, passed, acc in rows]


BASE = cohort(("a", True, 1.0), ("b", True, 0.9), ("c", False, 0.4), ("d", True, 0.8))


class CohortGateTests(unittest.TestCase):
    def test_identical_cohorts_pass(self):
        report = cohort_regression_gate(BASE, BASE)
        self.assertTrue(report.passed)
        self.assertEqual(report.matched, 4)
        self.assertEqual(report.pass_rate_delta, 0.0)

    def test_flip_to_fail_fails_gate_by_default(self):
        candidate = cohort(("a", True, 1.0), ("b", False, 0.5),
                           ("c", False, 0.4), ("d", True, 0.8))
        report = cohort_regression_gate(BASE, candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.flips_to_fail, ("b",))

    def test_flip_budget_allows_known_regression(self):
        candidate = cohort(("a", True, 1.0), ("b", False, 0.5),
                           ("c", True, 0.9), ("d", True, 0.8))
        report = cohort_regression_gate(
            BASE, candidate, max_flips_to_fail=1, max_pass_rate_drop=0.0)
        self.assertTrue(report.passed)
        self.assertEqual(report.flips_to_pass, ("c",))

    def test_unmatched_cases_named_not_dropped(self):
        candidate = cohort(("a", True, 1.0), ("z", True, 1.0))
        report = cohort_regression_gate(BASE, candidate)
        self.assertEqual(report.only_baseline, ("b", "c", "d"))
        self.assertEqual(report.only_candidate, ("z",))

    def test_metric_delta_and_tolerance(self):
        candidate = cohort(("a", True, 0.7), ("b", True, 0.7),
                           ("c", False, 0.4), ("d", True, 0.7))
        report = cohort_regression_gate(
            BASE, candidate, metric_tolerances={"accuracy": 0.05})
        self.assertFalse(report.passed)
        self.assertAlmostEqual(report.metric_deltas[0].delta, -0.15)

    def test_missing_metric_reports_none(self):
        report = cohort_regression_gate(BASE, BASE, metrics=["latency"])
        self.assertIsNone(report.metric_deltas[0].delta)
        self.assertTrue(report.passed)

    def test_no_matched_cases_fails(self):
        report = cohort_regression_gate(BASE, cohort(("z", True, 1.0)))
        self.assertFalse(report.passed)

    def test_duplicate_case_ids_rejected(self):
        with self.assertRaises(ValueError):
            cohort_regression_gate(BASE + BASE[:1], BASE)

    def test_missing_passed_rejected(self):
        with self.assertRaises(ValueError):
            cohort_regression_gate([{"id": "a"}], BASE)

    def test_markdown_names_verdict(self):
        self.assertIn("pass", cohort_regression_gate(BASE, BASE).to_markdown())


if __name__ == "__main__":
    unittest.main()
