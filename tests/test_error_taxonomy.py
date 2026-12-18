import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.error_taxonomy import error_taxonomy_report  # noqa: E402

REPORTS = [
    {"id": "a", "passed": True, "reasons": []},
    {"id": "b", "passed": False, "reasons": ["missing_call", "value_mismatch"]},
    {"id": "c", "passed": False, "reasons": ["missing_call"]},
    {"id": "d", "passed": False, "failures": [{"reason": "forbidden_call"}]},
]


class ErrorTaxonomyTests(unittest.TestCase):
    def test_reason_counts_and_top(self):
        report = error_taxonomy_report(REPORTS)
        self.assertEqual(report.cases, 4)
        self.assertEqual(report.failing_cases, 3)
        self.assertEqual(report.reason_counts["missing_call"], 2)
        self.assertEqual(report.top_reason, "missing_call")
        self.assertAlmostEqual(report.share("missing_call"), 2 / 3)

    def test_cooccurrence_counted(self):
        report = error_taxonomy_report(REPORTS)
        self.assertEqual(
            report.cooccurrence["missing_call + value_mismatch"], 1)

    def test_failing_without_reason_is_unspecified(self):
        report = error_taxonomy_report([{"passed": False}])
        self.assertEqual(report.reason_counts, {"unspecified": 1})

    def test_all_passing(self):
        report = error_taxonomy_report([{"passed": True}, {"passed": True}])
        self.assertEqual(report.failing_cases, 0)
        self.assertIsNone(report.top_reason)

    def test_empty_cohort(self):
        report = error_taxonomy_report([])
        self.assertEqual(report.cases, 0)
        self.assertIsNone(report.share("missing_call"))

    def test_markdown_ranks_reasons(self):
        self.assertIn("missing_call: 2", error_taxonomy_report(REPORTS).to_markdown())


if __name__ == "__main__":
    unittest.main()
