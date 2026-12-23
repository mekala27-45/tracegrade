import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.tool_coverage import tool_coverage_report  # noqa: E402

TRACES = [
    {"calls": [{"tool": "search"}, {"tool": "search"}, {"tool": "read"}]},
    {"calls": [{"tool": "mystery"}]},
]
CATALOG = ["search", "read", "write"]


class ToolCoverageTests(unittest.TestCase):
    def test_coverage_shape(self):
        report = tool_coverage_report(TRACES, CATALOG)
        self.assertEqual(report.catalog_tools, 3)
        self.assertEqual(report.uncalled, ("write",))
        self.assertEqual(report.unknown_calls, {"mystery": 1})
        self.assertEqual(report.calls_by_tool["search"], 2)

    def test_coverage_share(self):
        self.assertAlmostEqual(
            tool_coverage_report(TRACES, CATALOG).coverage_share, 2 / 3)

    def test_empty_catalog(self):
        report = tool_coverage_report(TRACES, [])
        self.assertIsNone(report.coverage_share)
        self.assertEqual(len(report.unknown_calls), 3)

    def test_no_traces(self):
        report = tool_coverage_report([], CATALOG)
        self.assertEqual(len(report.uncalled), 3)

    def test_markdown_counts(self):
        self.assertIn("Uncalled: 1",
                      tool_coverage_report(TRACES, CATALOG).to_markdown())


if __name__ == "__main__":
    unittest.main()
