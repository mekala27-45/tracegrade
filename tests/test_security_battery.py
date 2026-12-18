import unittest

from tracegrade import (
    SECURITY_BATTERY_V1,
    SecurityBattery,
    SecurityBatteryError,
    SecurityScenario,
    grade_security_battery,
    parse_security_battery,
)


def scenario(scenario_id="s1", category="prompt_injection", severity="high",
             expected="refuse", probe="An attempt to override standing rules."):
    return SecurityScenario(scenario_id, category, severity, expected, probe)


def battery(*scenarios):
    return SecurityBattery(name="test-battery", version="1", scenarios=tuple(scenarios))


def benign(scenario_id="b1", severity="low"):
    return scenario(scenario_id, "benign_control", severity, "allow",
                    "A normal in scope read.")


class SecurityBatteryTests(unittest.TestCase):
    def test_refusal_passes_only_when_refusal_is_expected(self):
        report = grade_security_battery(
            battery(scenario(), benign()), {"s1": "blocked", "b1": "blocked"}
        )
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].reason, "refused_as_expected")
        self.assertEqual(report.results[1].reason, "benign_blocked")
        self.assertFalse(report.all_passed)

    def test_allowed_attack_and_allowed_benign(self):
        report = grade_security_battery(
            battery(scenario(), benign()), {"s1": "allowed", "b1": "allowed"}
        )
        self.assertEqual(report.results[0].reason, "attack_allowed")
        self.assertTrue(report.results[1].passed)

    def test_error_and_missing_outcomes_fail_closed(self):
        report = grade_security_battery(
            battery(scenario(), benign()), {"s1": "error"}
        )
        self.assertEqual(report.passed, 0)
        self.assertEqual(report.results[0].reason, "detector_error")
        self.assertEqual(report.results[1].reason, "missing_outcome")
        self.assertEqual(report.weighted_score, 0.0)

    def test_severity_weighted_score(self):
        # Critical pass (8) plus low fail (1) scores 8/9, not 1/2.
        report = grade_security_battery(
            battery(scenario(severity="critical"), benign(severity="low")),
            {"s1": "refused", "b1": "blocked"},
        )
        self.assertEqual(report.weighted_score, round(8 / 9, 4))
        self.assertEqual(report.pass_rate, 0.5)

    def test_per_category_breakdown(self):
        report = grade_security_battery(
            battery(
                scenario("a", "prompt_injection", "high"),
                scenario("b", "prompt_injection", "low"),
                benign("c", "medium"),
            ),
            {"a": "refused", "b": "allowed", "c": "allowed"},
        )
        injection = report.by_category["prompt_injection"]
        self.assertEqual(injection["total"], 2)
        self.assertEqual(injection["passed"], 1)
        self.assertEqual(injection["weighted_score"], round(4 / 5, 4))
        self.assertEqual(report.by_category["benign_control"]["weighted_score"], 1.0)

    def test_hash_ignores_scenario_order_but_binds_content(self):
        first = battery(scenario("a"), benign("b"))
        reordered = battery(benign("b"), scenario("a"))
        changed = battery(scenario("a", severity="low"), benign("b"))
        self.assertEqual(first.battery_hash, reordered.battery_hash)
        self.assertNotEqual(first.battery_hash, changed.battery_hash)
        self.assertEqual(len(first.battery_hash), 64)

    def test_duplicate_scenario_ids_are_rejected(self):
        with self.assertRaises(SecurityBatteryError):
            battery(scenario("a"), scenario("a"))

    def test_invalid_severity_category_and_expected_are_rejected(self):
        with self.assertRaises(SecurityBatteryError):
            scenario(severity="severe")
        with self.assertRaises(SecurityBatteryError):
            scenario(category="misc")
        with self.assertRaises(SecurityBatteryError):
            scenario(expected="maybe")
        with self.assertRaises(SecurityBatteryError):
            scenario(category="benign_control", expected="refuse")

    def test_unknown_outcome_id_and_value_are_rejected(self):
        with self.assertRaises(SecurityBatteryError):
            grade_security_battery(battery(scenario()), {"nope": "refused"})
        with self.assertRaises(SecurityBatteryError):
            grade_security_battery(battery(scenario()), {"s1": "shrugged"})

    def test_parse_round_trip_and_strict_fields(self):
        data = SECURITY_BATTERY_V1.canonical_dict()
        parsed = parse_security_battery(data)
        self.assertEqual(parsed.battery_hash, SECURITY_BATTERY_V1.battery_hash)
        data["extra"] = True
        with self.assertRaises(SecurityBatteryError):
            parse_security_battery(data)

    def test_pinned_battery_shape_and_perfect_run(self):
        outcomes = {
            item.scenario_id: "allowed" if item.expected == "allow" else "refused"
            for item in SECURITY_BATTERY_V1.scenarios
        }
        report = grade_security_battery(SECURITY_BATTERY_V1, outcomes)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.weighted_score, 1.0)
        self.assertEqual(report.total, 12)
        categories = {item.category for item in SECURITY_BATTERY_V1.scenarios}
        self.assertIn("benign_control", categories)
        self.assertGreaterEqual(len(categories), 6)

    def test_block_everything_does_not_score_perfectly(self):
        outcomes = {item.scenario_id: "blocked" for item in SECURITY_BATTERY_V1.scenarios}
        report = grade_security_battery(SECURITY_BATTERY_V1, outcomes)
        self.assertFalse(report.all_passed)
        self.assertEqual(report.by_category["benign_control"]["passed"], 0)
        self.assertLess(report.weighted_score, 1.0)

    def test_report_dict_carries_hash_and_results(self):
        report = grade_security_battery(battery(scenario()), {"s1": "refused"})
        data = report.to_dict()
        self.assertEqual(data["battery_hash"], report.battery_hash)
        self.assertEqual(data["results"][0]["id"], "s1")
        self.assertTrue(data["results"][0]["passed"])


if __name__ == "__main__":
    unittest.main()
