import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.call_graph import call_graph_report  # noqa: E402


def trace(*names):
    return {"turns": [{"calls": [{"name": name}]} for name in names]}


class CallGraphTests(unittest.TestCase):
    def test_transitions_counted(self):
        report = call_graph_report([
            trace("search", "book", "confirm"),
            trace("search", "book", "cancel"),
        ])
        self.assertEqual(report.transitions["search"]["book"], 2)
        self.assertEqual(report.tool_counts["book"], 2)
        self.assertEqual(report.entry_tools, {"search": 2})
        self.assertEqual(report.top_transitions(1), (("search", "book", 2),))

    def test_dead_ends_named(self):
        report = call_graph_report([trace("search", "book")])
        self.assertEqual(report.dead_ends, ("book",))

    def test_self_loops_counted(self):
        report = call_graph_report([trace("poll", "poll", "poll", "done")])
        self.assertEqual(report.self_loops, {"poll": 2})

    def test_missing_expected_handoff_named(self):
        report = call_graph_report(
            [trace("search", "book")],
            expected_transitions=[("search", "book"), ("book", "confirm")],
        )
        self.assertEqual(report.missing_expected, (("book", "confirm"),))

    def test_empty_traces(self):
        report = call_graph_report([{"turns": []}, trace()])
        self.assertEqual(report.traces, 2)
        self.assertEqual(report.total_calls, 0)

    def test_argument_values_not_in_output(self):
        row = {"turns": [{"calls": [{"name": "book", "args": {"patient": "Secret"}}]}]}
        self.assertNotIn("Secret", str(call_graph_report([row]).to_dict()))

    def test_bad_trace_rejected(self):
        with self.assertRaises(ValueError):
            call_graph_report([{"no_turns": True}])


if __name__ == "__main__":
    unittest.main()
