import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tracegrade.state_churn import state_churn_report  # noqa: E402


def trace(*states):
    return {"turns": [{"state": state} for state in states]}


class StateChurnTests(unittest.TestCase):
    def test_changes_counted_per_key(self):
        report = state_churn_report([
            trace({"booked": None}, {"booked": "a"}, {"booked": "a"}),
            trace({"booked": None}, {"booked": "b"}),
        ])
        key = report.keys[0]
        self.assertEqual(key.key, "booked")
        self.assertEqual(key.changes, 2)
        self.assertEqual(key.traces, 2)

    def test_flapping_key_named(self):
        report = state_churn_report([
            trace({"mode": "a"}, {"mode": "b"}, {"mode": "a"}),
            trace({"mode": "a"}, {"mode": "b"}, {"mode": "c"}),
        ])
        self.assertEqual(report.flapping_keys, ("mode",))
        self.assertEqual(report.keys[0].flapping_traces, 1)

    def test_values_not_in_output(self):
        report = state_churn_report([trace({"patient": "Secret"}, {"patient": "Other"})])
        self.assertNotIn("Secret", str(report.to_dict()))

    def test_stable_key_zero_changes(self):
        report = state_churn_report([trace({"x": 1}, {"x": 1})])
        self.assertEqual(report.keys[0].changes, 0)

    def test_empty_cohort(self):
        report = state_churn_report([])
        self.assertEqual(report.traces, 0)
        self.assertEqual(report.keys, ())

    def test_bad_trace_rejected(self):
        with self.assertRaises(ValueError):
            state_churn_report([{"nope": []}])


if __name__ == "__main__":
    unittest.main()
