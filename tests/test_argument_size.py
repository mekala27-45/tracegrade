import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.argument_size import argument_size_report  # noqa: E402

TRACES = [
    {"id": "a", "calls": [
        {"tool": "search", "arguments": {"q": "x"}},
        {"tool": "write", "arguments": {"body": "y" * 9000}},
    ]},
]


class ArgumentSizeTests(unittest.TestCase):
    def test_size_shape(self):
        report = argument_size_report(TRACES, budget_bytes=8192)
        self.assertEqual(report.calls, 2)
        self.assertEqual(len(report.over_budget), 1)
        self.assertEqual(report.over_budget[0][0], "write")
        self.assertGreater(report.by_tool["write"], 9000)

    def test_values_absent(self):
        self.assertNotIn("yyyy", str(argument_size_report(TRACES).to_dict()))

    def test_over_budget_share(self):
        self.assertAlmostEqual(argument_size_report(TRACES).over_budget_share, 0.5)

    def test_empty_cohort(self):
        report = argument_size_report([])
        self.assertEqual(report.calls, 0)
        self.assertIsNone(report.over_budget_share)

    def test_bad_budget_rejected(self):
        with self.assertRaises(ValueError):
            argument_size_report([], budget_bytes=0)


if __name__ == "__main__":
    unittest.main()
