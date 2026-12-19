import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.tool_latency import tool_latency_report  # noqa: E402

TRACES = [
    {"id": "a", "calls": [
        {"tool": "search", "duration_ms": 100},
        {"tool": "search", "duration_ms": 300},
        {"tool": "read", "duration_ms": 50},
        {"tool": "read"},
    ]},
]


class ToolLatencyTests(unittest.TestCase):
    def test_tool_totals_and_order(self):
        report = tool_latency_report(TRACES)
        self.assertEqual(report.calls, 4)
        self.assertEqual(report.undated_calls, 1)
        self.assertEqual(report.slowest_tool, "search")
        self.assertEqual(report.total_ms, 450.0)

    def test_median_and_tail(self):
        search = tool_latency_report(TRACES).tools[0]
        self.assertEqual(search.median_ms, 200.0)
        self.assertEqual(search.p90_ms, 300.0)

    def test_missing_duration_not_zero(self):
        report = tool_latency_report([{"calls": [{"tool": "read"}]}])
        self.assertEqual(report.tools, ())
        self.assertEqual(report.undated_calls, 1)

    def test_empty_cohort(self):
        report = tool_latency_report([])
        self.assertEqual(report.calls, 0)
        self.assertIsNone(report.slowest_tool)

    def test_markdown_names_slowest(self):
        self.assertIn("search", tool_latency_report(TRACES).to_markdown())


if __name__ == "__main__":
    unittest.main()
