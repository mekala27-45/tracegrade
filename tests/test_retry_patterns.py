import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.retry_patterns import retry_pattern_report  # noqa: E402

TRACES = [
    {"id": "loop", "calls": [
        {"tool": "search", "arguments": {"q": "x"}},
        {"tool": "search", "arguments": {"q": "x"}},
        {"tool": "search", "arguments": {"q": "x"}},
    ]},
    {"id": "searching", "calls": [
        {"tool": "search", "arguments": {"q": "x"}},
        {"tool": "search", "arguments": {"q": "y"}},
        {"tool": "read", "arguments": {"id": 1}},
    ]},
]


class RetryPatternTests(unittest.TestCase):
    def test_exact_repeats_counted(self):
        report = retry_pattern_report(TRACES)
        self.assertEqual(report.calls, 6)
        self.assertEqual(report.exact_repeats, 2)
        self.assertEqual(report.repeats_by_tool, {"search": 2})

    def test_loop_heavy_named(self):
        report = retry_pattern_report(TRACES, loop_share=0.5)
        self.assertEqual(report.loop_heavy_traces, ("loop",))

    def test_changing_arguments_not_repeats(self):
        report = retry_pattern_report([TRACES[1]])
        self.assertEqual(report.exact_repeats, 0)

    def test_empty_cohort(self):
        report = retry_pattern_report([])
        self.assertEqual(report.traces, 0)
        self.assertIsNone(report.repeat_share)

    def test_argument_values_absent(self):
        self.assertNotIn("'q'", str(retry_pattern_report(TRACES).to_dict()))


if __name__ == "__main__":
    unittest.main()
