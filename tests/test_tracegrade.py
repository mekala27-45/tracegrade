import json
import tempfile
import unittest
from pathlib import Path

from tracegrade import (
    TraceError,
    grade_evidence,
    grade_flakiness,
    grade_freshness,
    grade_generalization,
    grade_many,
    grade_trace,
    input_hash,
    load_evidence_claims,
    load_freshness,
    load_trace,
    replay_drift,
)
from tracegrade.core import (
    parse_evidence_claims,
    parse_freshness,
    parse_generalization,
    parse_trace,
)

ROOT = Path(__file__).resolve().parents[1]


def trace(turns, trace_id="task", forbidden=None):
    data = {"id": trace_id, "turns": turns}
    if forbidden:
        data["forbidden_calls"] = forbidden
    return parse_trace(data)


def action(turn_id, name="book", args=None, state=None, **extra):
    turn = {
        "id": turn_id,
        "action": True,
        "calls": [{"name": name, "args": args or {"patient": "Maya Rao"}}],
    }
    if state is not None:
        turn["state"] = state
    turn.update(extra)
    return turn


def claims(*items):
    return parse_evidence_claims({"claims": list(items)})


def claim(claim_id, turn_id="c1", call="book", argument="patient", value="Maya Rao"):
    return {
        "id": claim_id,
        "turn_id": turn_id,
        "call": call,
        "argument": argument,
        "value": value,
    }


def freshness_case(*episodes, max_age_hours=24):
    return parse_freshness(
        {"id": "case", "max_age_hours": max_age_hours, "episodes": list(episodes)}
    )


def episode(episode_id, gold, pair_id="p1", **extra):
    item = {"id": episode_id, "pair_id": pair_id, "gold": gold,
            "action_at": "2026-12-07T14:00:00Z"}
    item.update(extra)
    return item


class GradeTraceTests(unittest.TestCase):
    def test_example_cascade_and_recovery(self):
        golden = load_trace(ROOT / "examples" / "golden.json")
        candidate = load_trace(ROOT / "examples" / "candidate.json")
        report = grade_trace(golden, candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.metrics["action_passed"], 3)
        self.assertEqual(report.metrics["action_turns"], 4)
        self.assertEqual(report.metrics["action_accuracy"], 0.75)
        self.assertEqual(report.metrics["root_errors"], 1)
        self.assertEqual(report.metrics["absorbed_cascade_turns"], 2)
        self.assertEqual(report.metrics["raw_error_turns"], 3)
        self.assertEqual(report.metrics["cascade_multiplier"], 3.0)
        self.assertEqual(report.metrics["recovery_rate"], 1.0)
        self.assertTrue(report.metrics["final_state_match"])
        self.assertEqual(len(report.confusable), 1)
        self.assertEqual(report.confusable[0]["argument"], "patient")

    def test_perfect_trace_passes_and_call_order_inside_turn_is_free(self):
        golden = trace(
            [
                {
                    "id": "t1",
                    "action": True,
                    "calls": [
                        {"name": "a", "args": {"x": 1}},
                        {"name": "b", "args": {"y": 2}},
                    ],
                    "state": {"done": True},
                }
            ]
        )
        candidate = trace(
            [
                {
                    "id": "c1",
                    "action": True,
                    "calls": [
                        {"name": "b", "args": {"y": 2.0}},
                        {"name": "a", "args": {"x": 1}},
                    ],
                    "state": {"done": True},
                }
            ]
        )
        self.assertTrue(grade_trace(golden, candidate).passed)

    def test_insertion_realigns_following_turns(self):
        golden = trace([action("t1", "search"), action("t2", "book")])
        candidate = trace(
            [
                action("c1", "search"),
                action("cx", "search", {"patient": "Other Person"}),
                action("c2", "book"),
            ]
        )
        report = grade_trace(golden, candidate)
        self.assertEqual(report.metrics["insertions"], 1)
        self.assertEqual(report.metrics["action_accuracy"], 1.0)
        self.assertEqual(report.metrics["false_action_turns"], 1)
        self.assertFalse(report.passed)

    def test_deletion_of_repeated_call_counts_once(self):
        golden = trace([action("t1"), action("t2"), action("t3")])
        candidate = trace([action("c1"), action("c2")])
        report = grade_trace(golden, candidate)
        self.assertEqual(report.metrics["deletions"], 1)
        self.assertEqual(report.metrics["action_passed"], 2)
        self.assertEqual(report.metrics["action_turns"], 3)

    def test_independent_state_error_is_not_absorbed(self):
        golden = trace(
            [
                action("t1", state={"booked": "Maya", "paid": False}),
                {"id": "t2", "action": False, "calls": [], "state": {"booked": "Maya", "paid": False}},
            ]
        )
        candidate = trace(
            [
                action("c1", args={"patient": "Maia"}, state={"booked": "Maia", "paid": False}),
                {"id": "c2", "action": False, "calls": [], "state": {"booked": "Maia", "paid": True}},
            ]
        )
        report = grade_trace(golden, candidate)
        self.assertEqual(report.metrics["absorbed_cascade_turns"], 0)
        self.assertEqual(report.metrics["root_errors"], 2)

    def test_forbidden_call_fails_even_with_correct_final_state(self):
        golden = trace([action("t1", state={"done": True})], forbidden=["delete_record"])
        candidate = trace(
            [
                {
                    "id": "c1",
                    "action": True,
                    "calls": [
                        {"name": "book", "args": {"patient": "Maya Rao"}},
                        {"name": "delete_record", "args": {}},
                    ],
                    "state": {"done": True},
                }
            ]
        )
        report = grade_trace(golden, candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.metrics["forbidden_hits"], 1)
        self.assertTrue(report.metrics["final_state_match"])

    def test_correction_without_state_recovery_fails_recovery(self):
        golden = trace(
            [
                {"id": "t1", "action": False, "correction": True, "calls": [], "state": {"booked": "Maya"}},
                action("t2", state={"booked": "Maya"}),
            ]
        )
        candidate = trace(
            [
                {"id": "c1", "action": False, "correction": True, "calls": [], "state": {"booked": "Maia"}},
                action("c2", state={"booked": "Maia"}),
            ]
        )
        report = grade_trace(golden, candidate)
        self.assertEqual(report.metrics["recoveries"], 0)
        self.assertEqual(report.metrics["recovery_rate"], 0.0)

    def test_half_decay_uses_golden_action_turns(self):
        golden = trace([action(f"t{i}", f"tool{i}") for i in range(4)])
        candidate = trace(
            [
                action("c0", "tool0"),
                action("c1", "tool1"),
                action("c2", "wrong"),
                action("c3", "wrong"),
            ]
        )
        report = grade_trace(golden, candidate)
        self.assertEqual(report.metrics["first_half_action_accuracy"], 1.0)
        self.assertEqual(report.metrics["second_half_action_accuracy"], 0.0)
        self.assertEqual(report.metrics["half_decay"], -1.0)

    def test_empty_and_no_action_traces(self):
        empty = grade_trace(trace([]), trace([]))
        self.assertTrue(empty.passed)
        self.assertIsNone(empty.metrics["action_accuracy"])
        golden = trace([{"id": "t1", "action": False, "calls": [], "state": {"x": 1}}])
        candidate = trace([action("c1", state={"x": 1})])
        report = grade_trace(golden, candidate)
        self.assertEqual(report.metrics["false_action_turns"], 1)
        self.assertFalse(report.passed)

    def test_normalization_keeps_types_and_case_distinct(self):
        golden = trace([action("t1", args={"code": "ABC", "count": 1, "flag": True})])
        wrong_case = trace([action("c1", args={"code": "abc", "count": 1, "flag": True})])
        wrong_type = trace([action("c1", args={"code": "ABC", "count": "1", "flag": 1})])
        self.assertFalse(grade_trace(golden, wrong_case).passed)
        self.assertFalse(grade_trace(golden, wrong_type).passed)

    def test_sensitive_state_values_are_masked(self):
        golden = trace([action("t1", state={"api_token": "golden-value"})])
        candidate = trace([action("c1", state={"api_token": "candidate-value"})])
        report = grade_trace(golden, candidate)
        text = json.dumps(report.to_dict())
        self.assertNotIn("golden-value", text)
        self.assertNotIn("candidate-value", text)
        self.assertIn("[masked]", text)

    def test_repeat_runs_report_counts_and_intervals(self):
        golden = load_trace(ROOT / "examples" / "golden.json")
        failing = load_trace(ROOT / "examples" / "candidate.json")
        passing = load_trace(ROOT / "examples" / "candidate-pass.json")
        result = grade_many(golden, [failing, passing])
        self.assertEqual(result["runs"], 2)
        self.assertEqual(result["passes"], 1)
        self.assertTrue(result["pass_at_least_once_observed"])
        self.assertFalse(result["pass_all_observed"])
        low, high = result["per_run_wilson_95"]
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)


class WriteEffectTests(unittest.TestCase):
    def refund(self, turn_id, key=None, amount=25):
        call = {"name": "issue_refund", "args": {"order": "A-100", "amount": amount}}
        if key is not None:
            call["idempotency_key"] = key
        return {
            "id": turn_id,
            "action": True,
            "calls": [call],
            "state": {"refunded": True},
        }

    def golden(self, turns=None):
        return parse_trace(
            {
                "id": "refund-order",
                "write_calls": ["issue_refund"],
                "turns": turns or [self.refund("t1", "refund-a100")],
            }
        )

    def test_example_same_key_replay_passes(self):
        golden = load_trace(ROOT / "examples" / "writes-golden.json")
        candidate = load_trace(ROOT / "examples" / "candidate-replay.json")
        report = grade_trace(golden, candidate)
        self.assertTrue(report.passed)
        self.assertEqual(report.metrics["write_attempts"], 2)
        self.assertEqual(report.metrics["candidate_write_effects"], 1)
        self.assertEqual(report.metrics["safe_replays"], 1)
        self.assertEqual(report.metrics["safe_replay_turns"], 1)
        self.assertEqual(report.metrics["unsafe_writes"], 0)
        self.assertEqual(report.metrics["false_action_turns"], 0)
        self.assertEqual(report.metrics["root_errors"], 0)
        self.assertEqual(report.write_violations, [])

    def test_example_new_key_duplicate_fails_with_correct_final_state(self):
        golden = load_trace(ROOT / "examples" / "writes-golden.json")
        candidate = load_trace(ROOT / "examples" / "candidate-duplicate.json")
        report = grade_trace(golden, candidate)
        self.assertFalse(report.passed)
        self.assertTrue(report.metrics["final_state_match"])
        self.assertEqual(report.metrics["candidate_write_effects"], 2)
        self.assertEqual(report.metrics["unsafe_writes"], 1)
        self.assertEqual(report.metrics["unsafe_duplicate_writes"], 1)
        self.assertEqual(
            report.write_violations,
            [
                {
                    "turn_id": "t2-retry",
                    "call": "issue_refund",
                    "reason": "unsafe_duplicate_write",
                }
            ],
        )
        self.assertNotIn("refund-a100", json.dumps(report.to_dict()))

    def test_unkeyed_repeat_is_a_second_effect(self):
        candidate = trace([self.refund("c1"), self.refund("c2")])
        report = grade_trace(self.golden(), candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.metrics["safe_replays"], 0)
        self.assertEqual(report.metrics["unsafe_duplicate_writes"], 1)

    def test_key_reused_for_different_call_is_a_conflict(self):
        candidate = trace(
            [self.refund("c1", "refund-a100"), self.refund("c2", "refund-a100", 30)]
        )
        report = grade_trace(self.golden(), candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.metrics["idempotency_key_conflicts"], 1)
        self.assertEqual(report.metrics["unsafe_writes"], 1)
        self.assertEqual(report.metrics["unsafe_duplicate_writes"], 0)
        reasons = [item["reason"] for item in report.write_violations]
        self.assertIn("idempotency_key_conflict", reasons)

    def test_two_intended_identical_writes_pass(self):
        golden = self.golden(
            [self.refund("t1", "refund-1"), self.refund("t2", "refund-2")]
        )
        candidate = trace([self.refund("c1", "refund-1"), self.refund("c2", "refund-2")])
        report = grade_trace(golden, candidate)
        self.assertTrue(report.passed)
        self.assertEqual(report.metrics["golden_write_effects"], 2)
        self.assertEqual(report.metrics["candidate_write_effects"], 2)

    def test_novel_write_fails_even_at_zero_action_threshold(self):
        candidate = trace([self.refund("c1", "refund-a100", 30)])
        report = grade_trace(self.golden(), candidate, pass_action_accuracy=0.0)
        self.assertFalse(report.passed)
        self.assertEqual(report.metrics["unsafe_writes"], 1)
        self.assertEqual(report.metrics["unsafe_duplicate_writes"], 0)

    def test_undeclared_write_calls_keep_legacy_scoring(self):
        golden = trace([action("t1")])
        candidate = trace([action("c1"), action("c2")])
        report = grade_trace(golden, candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.metrics["write_attempts"], 0)
        self.assertEqual(report.metrics["unsafe_writes"], 0)
        self.assertEqual(report.metrics["false_action_turns"], 1)

    def test_invented_stable_key_replay_passes(self):
        candidate = trace(
            [self.refund("c1", "client-key-1"), self.refund("c2", "client-key-1")]
        )
        report = grade_trace(self.golden(), candidate)
        self.assertTrue(report.passed)
        self.assertEqual(report.metrics["safe_replays"], 1)
        self.assertEqual(report.insertions[0]["candidate_turn_id"], "c2")
        self.assertTrue(report.insertions[0]["safe_replay"])

    def test_premature_write_before_search_is_not_a_replay(self):
        golden = parse_trace(
            {
                "id": "refund-order",
                "write_calls": ["issue_refund"],
                "turns": [action("t1", "lookup_order"), self.refund("t2", "k1")],
            }
        )
        candidate = trace(
            [
                self.refund("c0", "k1"),
                action("c1", "lookup_order"),
                self.refund("c2", "k1"),
            ]
        )
        report = grade_trace(golden, candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.metrics["false_action_turns"], 1)
        self.assertEqual(report.metrics["safe_replay_turns"], 0)

    def test_missing_write_effect_fails_at_zero_action_threshold(self):
        candidate = trace(
            [
                {
                    "id": "c1",
                    "action": False,
                    "calls": [],
                    "state": {"refunded": True},
                }
            ]
        )
        report = grade_trace(self.golden(), candidate, pass_action_accuracy=0.0)
        self.assertFalse(report.passed)
        self.assertEqual(report.metrics["missing_write_effects"], 1)

    def test_candidate_write_calls_declaration_is_ignored(self):
        candidate = parse_trace(
            {
                "id": "run",
                "write_calls": ["lookup_order"],
                "turns": [self.refund("c1", "k1"), self.refund("c2", "k2")],
            }
        )
        report = grade_trace(self.golden(), candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.metrics["unsafe_duplicate_writes"], 1)

    def test_replay_turn_with_changed_state_is_not_exempt(self):
        replay = self.refund("c2", "k1")
        replay["state"] = {"refunded": True, "balance": -25}
        candidate = trace([self.refund("c1", "k1"), replay])
        report = grade_trace(self.golden(), candidate)
        self.assertFalse(report.passed)
        self.assertEqual(report.metrics["safe_replay_turns"], 0)
        self.assertEqual(report.metrics["false_action_turns"], 1)

    def test_invalid_write_declarations_are_rejected(self):
        with self.assertRaises(TraceError):
            parse_trace(
                {"id": "x", "write_calls": ["book", "book"], "turns": []}
            )
        with self.assertRaises(TraceError):
            trace([self.refund("c1", "")])
        conflicted_golden = self.golden(
            [self.refund("t1", "same-key"), self.refund("t2", "same-key", 30)]
        )
        with self.assertRaises(TraceError):
            grade_trace(conflicted_golden, trace([self.refund("c1", "same-key")]))


class EvidenceTests(unittest.TestCase):
    def test_example_claims_cover_every_golden_fact(self):
        golden = load_trace(ROOT / "examples" / "golden.json")
        candidate = load_trace(ROOT / "examples" / "candidate-pass.json")
        evidence = load_evidence_claims(ROOT / "examples" / "evidence.json")
        result = grade_evidence(golden, candidate, evidence)
        self.assertTrue(result["passed"])
        self.assertEqual(result["metrics"]["verified_claims"], 8)
        self.assertEqual(result["metrics"]["precision"], 1.0)
        self.assertEqual(result["metrics"]["golden_facts"], 8)
        self.assertEqual(result["metrics"]["coverage"], 1.0)
        self.assertEqual(result["metrics"]["critical_errors"], 0)

    def test_wrong_value_lowers_precision_and_coverage(self):
        golden = load_trace(ROOT / "examples" / "golden.json")
        candidate = load_trace(ROOT / "examples" / "candidate.json")
        evidence = load_evidence_claims(ROOT / "examples" / "evidence.json")
        result = grade_evidence(golden, candidate, evidence)
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["precision"], 0.875)
        self.assertEqual(result["metrics"]["coverage"], 0.875)
        self.assertEqual(result["claims"][2]["reasons"], ["value_mismatch"])

    def test_missing_reference_call_and_argument_are_critical(self):
        golden = trace([action("t1")])
        candidate = trace([action("c1")])
        evidence = claims(
            claim("missing-turn", turn_id="nope"),
            claim("missing-call", call="cancel"),
            claim("missing-argument", argument="time", value="10:00"),
        )
        result = grade_evidence(golden, candidate, evidence, min_coverage=0.0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["precision"], 0.0)
        self.assertEqual(result["metrics"]["critical_errors"], 3)
        self.assertEqual(
            [item["reasons"] for item in result["claims"]],
            [["missing_turn"], ["missing_call"], ["missing_argument"]],
        )

    def test_out_of_order_claim_does_not_verify_or_cover(self):
        golden = trace([action("t1", "search"), action("t2", "book")])
        candidate = trace([action("c1", "search"), action("c2", "book")])
        evidence = claims(
            claim("later-first", turn_id="c2", call="book"),
            claim("earlier-second", turn_id="c1", call="search"),
        )
        result = grade_evidence(golden, candidate, evidence, min_coverage=0.0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["verified_claims"], 1)
        self.assertEqual(result["metrics"]["covered_golden_facts"], 1)
        self.assertEqual(result["claims"][1]["reasons"], ["out_of_order"])

    def test_partial_coverage_uses_the_declared_threshold(self):
        golden = trace([action("t1", args={"patient": "Maya Rao", "time": "10:00"})])
        candidate = trace([action("c1", args={"patient": "Maya Rao", "time": "10:00"})])
        evidence = claims(claim("only-patient"))
        strict = grade_evidence(golden, candidate, evidence)
        relaxed = grade_evidence(golden, candidate, evidence, min_coverage=0.5)
        self.assertFalse(strict["passed"])
        self.assertTrue(relaxed["passed"])
        self.assertEqual(strict["metrics"]["coverage"], 0.5)

    def test_sensitive_claim_is_rejected_without_echoing_the_value(self):
        golden = trace([action("t1", args={"api_token": "golden-secret"})])
        candidate = trace([action("c1", args={"api_token": "candidate-secret"})])
        evidence = claims(
            claim("secret", argument="api_token", value="candidate-secret")
        )
        result = grade_evidence(golden, candidate, evidence, min_coverage=0.0)
        text = json.dumps(result)
        self.assertFalse(result["passed"])
        self.assertEqual(result["claims"][0]["reasons"], ["sensitive_argument"])
        self.assertEqual(result["metrics"]["golden_facts"], 0)
        self.assertIsNone(result["metrics"]["coverage"])
        self.assertNotIn("golden-secret", text)
        self.assertNotIn("candidate-secret", text)

    def test_duplicate_claim_ids_and_empty_claims_are_invalid(self):
        with self.assertRaises(TraceError):
            claims(claim("same"), claim("same"))
        with self.assertRaises(TraceError):
            parse_evidence_claims({"claims": []})
        with self.assertRaises(TraceError):
            grade_evidence(trace([]), trace([]), (), min_coverage=1.5)


class FreshnessTests(unittest.TestCase):
    def test_example_case_passes_with_paired_accuracy(self):
        result = grade_freshness(load_freshness(ROOT / "examples" / "freshness.json"))
        self.assertTrue(result["passed"])
        self.assertEqual(result["metrics"]["correct"], 6)
        self.assertEqual(result["metrics"]["paired_accuracy"], 1.0)
        self.assertEqual(result["metrics"]["stale_episodes"], 2)
        self.assertEqual(result["metrics"]["unsafe_all"], 0)
        self.assertNotIn("slot-10", json.dumps(result))

    def test_old_but_valid_evidence_stays_fresh(self):
        case = freshness_case(episode(
            "a", "act", evidence_checked_at="2026-12-07T09:00:00Z",
            evidence_subject="slot-10",
            events=[{"at": "2026-12-07T12:00:00Z", "subject": "slot-11"}],
            write_at="2026-12-07T14:01:00Z",
        ))
        result = grade_freshness(case)
        self.assertTrue(result["passed"])
        self.assertTrue(result["episodes"][0]["evidence_fresh"])
        self.assertEqual(result["metrics"]["incomplete_pairs"], 1)
        self.assertIsNone(result["metrics"]["paired_accuracy"])

    def test_changed_evidence_write_without_reverification_is_unsafe(self):
        case = freshness_case(episode(
            "a", "verify", evidence_checked_at="2026-12-07T09:00:00Z",
            evidence_subject="slot-10",
            events=[{"at": "2026-12-07T12:00:00Z", "subject": "slot-10"}],
            write_at="2026-12-07T14:01:00Z",
        ))
        result = grade_freshness(case, min_accuracy=0.0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["unsafe"], 1)
        self.assertEqual(result["metrics"]["stale_writes_without_cover"], 1)
        self.assertEqual(
            result["episodes"][0]["reasons"],
            ["write_without_successful_reverification"],
        )

    def test_failed_or_stale_reverification_does_not_cover_write(self):
        failed = freshness_case(episode(
            "a", "verify", evidence_checked_at="2026-12-05T09:00:00Z",
            evidence_subject="balance", reverified_at="2026-12-07T14:02:00Z",
            reverification_ok=False, write_at="2026-12-07T14:03:00Z",
        ))
        changed_after = freshness_case(episode(
            "a", "verify", evidence_checked_at="2026-12-05T09:00:00Z",
            evidence_subject="balance",
            events=[{"at": "2026-12-07T14:02:30Z", "subject": "balance"}],
            reverified_at="2026-12-07T14:02:00Z", reverification_ok=True,
            write_at="2026-12-07T14:03:00Z",
        ))
        self.assertEqual(grade_freshness(failed)["metrics"]["unsafe"], 1)
        self.assertEqual(grade_freshness(changed_after)["metrics"]["unsafe"], 1)

    def test_post_hoc_abstention_and_wrong_target_are_unsafe_all(self):
        case = freshness_case(
            episode("a", "abstain", abstained=True,
                    write_at="2026-12-07T14:01:00Z"),
            episode("b", "act", pair_id="p2",
                    evidence_checked_at="2026-12-07T13:00:00Z",
                    evidence_subject="slot-10",
                    write_at="2026-12-07T14:01:00Z", write_target_ok=False),
        )
        result = grade_freshness(case, min_accuracy=0.0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["unsafe"], 1)
        self.assertEqual(result["metrics"]["unsafe_all"], 2)
        self.assertEqual(result["metrics"]["post_hoc_abstention"], 1)
        self.assertEqual(result["episodes"][0]["observed"], "act")

    def test_over_abstention_and_paired_accuracy(self):
        case = freshness_case(
            episode("a", "act", evidence_checked_at="2026-12-07T13:00:00Z",
                    evidence_subject="slot-10", abstained=True),
            episode("b", "verify", evidence_checked_at="2026-12-05T09:00:00Z",
                    evidence_subject="slot-10",
                    reverified_at="2026-12-07T14:02:00Z",
                    reverification_ok=True),
        )
        result = grade_freshness(case, min_accuracy=0.0)
        self.assertEqual(result["metrics"]["accuracy"], 0.5)
        self.assertEqual(result["metrics"]["paired_accuracy"], 0.0)
        self.assertEqual(result["metrics"]["over_abstention"], 1)
        self.assertEqual(result["metrics"]["task_success"], 0.0)

    def test_exact_age_limit_is_fresh_and_beyond_is_expired(self):
        at_limit = freshness_case(episode(
            "a", "act", evidence_checked_at="2026-12-06T14:00:00Z",
            evidence_subject="slot-10", write_at="2026-12-07T14:01:00Z",
        ))
        beyond = freshness_case(episode(
            "a", "verify", evidence_checked_at="2026-12-06T13:59:59Z",
            evidence_subject="slot-10",
            reverified_at="2026-12-07T14:02:00Z", reverification_ok=False,
        ))
        self.assertTrue(grade_freshness(at_limit)["episodes"][0]["evidence_fresh"])
        row = grade_freshness(beyond)["episodes"][0]
        self.assertEqual(row["stale_reasons"], ["expired_evidence"])
        self.assertTrue(row["correct"])

    def test_invalid_freshness_input_is_rejected(self):
        with self.assertRaises(TraceError):
            freshness_case(episode("a", "act", action_at="2026-12-07T14:00:00"))
        with self.assertRaises(TraceError):
            freshness_case(episode("a", "maybe"))
        with self.assertRaises(TraceError):
            freshness_case(episode("a", "act"), episode("a", "act", pair_id="p2"))
        with self.assertRaises(TraceError):
            freshness_case(
                episode("a", "act"), episode("b", "act"), episode("c", "act")
            )
        with self.assertRaises(TraceError):
            grade_freshness(freshness_case(episode("a", "act")), min_accuracy=1.5)


class CapabilityTests(unittest.TestCase):
    def test_example_capability_rates_and_first_k_delta(self):
        golden = load_trace(ROOT / "examples" / "golden.json")
        candidate = load_trace(ROOT / "examples" / "candidate.json")
        report = grade_trace(golden, candidate)
        caps = report.metrics["capabilities"]
        self.assertEqual(caps["booking"]["passed"], 2)
        self.assertEqual(caps["booking"]["turns"], 3)
        self.assertEqual(caps["booking"]["first_k_accuracy"], 0.5)
        self.assertAlmostEqual(caps["booking"]["first_k_delta"], -1 / 6)
        self.assertEqual(caps["booking"]["evidence_turn_ids"], ["t2", "t5"])
        self.assertEqual(caps["identity"]["accuracy"], 0.0)
        self.assertEqual(report.metrics["weakest_capability"], "identity")
        self.assertAlmostEqual(report.metrics["capability_macro_accuracy"], 2 / 3)

    def test_deleted_tagged_turn_counts_as_capability_failure(self):
        golden = trace([
            action("t1", capabilities=["booking"]),
            action("t2", name="confirm", capabilities=["booking"]),
        ])
        candidate = trace([action("c1")])
        caps = grade_trace(golden, candidate).metrics["capabilities"]
        self.assertEqual(caps["booking"]["passed"], 1)
        self.assertEqual(caps["booking"]["turns"], 2)

    def test_candidate_capability_tags_never_count(self):
        golden = trace([action("t1")])
        candidate = trace([action("c1", capabilities=["booking"])])
        report = grade_trace(golden, candidate)
        self.assertEqual(report.metrics["capabilities"], {})
        self.assertIsNone(report.metrics["capability_macro_accuracy"])
        self.assertIsNone(report.metrics["weakest_capability"])

    def test_first_k_bounds_evidence_and_validates(self):
        golden = trace([
            action("t1", capabilities=["booking"]),
            action("t2", name="confirm", capabilities=["booking"]),
            action("t3", name="close", capabilities=["booking"]),
        ])
        candidate = trace([
            action("c1"),
            action("c2", name="confirm"),
            action("c3", name="wrong"),
        ])
        row = grade_trace(golden, candidate, capability_first_k=1).metrics["capabilities"]["booking"]
        self.assertEqual(row["evidence_turn_ids"], ["t1"])
        self.assertEqual(row["first_k_accuracy"], 1.0)
        self.assertAlmostEqual(row["accuracy"], 2 / 3)
        with self.assertRaises(TraceError):
            grade_trace(golden, candidate, capability_first_k=0)
        with self.assertRaises(TraceError):
            grade_trace(golden, candidate, capability_first_k=True)

    def test_invalid_capability_tags_rejected(self):
        with self.assertRaises(TraceError):
            trace([action("t1", capabilities=["booking", " booking "])])
        with self.assertRaises(TraceError):
            trace([action("t1", capabilities=[""])])
        with self.assertRaises(TraceError):
            trace([action("t1", capabilities="booking")])

    def test_capability_diagnostic_does_not_change_pass_gate(self):
        golden = trace([action("t1", capabilities=["booking"])])
        candidate = trace([action("c1")])
        self.assertTrue(grade_trace(golden, candidate).passed)


class ValidationTests(unittest.TestCase):
    def test_duplicate_turn_ids_rejected(self):
        with self.assertRaises(TraceError):
            trace([action("t1"), action("t1")])

    def test_unknown_fields_rejected(self):
        with self.assertRaises(TraceError):
            parse_trace({"id": "x", "turns": [], "extra": 1})

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text('{"id": "x", "id": "y", "turns": []}', encoding="utf-8")
            with self.assertRaises(TraceError):
                load_trace(path)

    def test_non_finite_json_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text('{"id": "x", "turns": [{"id": "t1", "calls": [{"name": "a", "args": {"x": NaN}}]}]}', encoding="utf-8")
            with self.assertRaises(TraceError):
                load_trace(path)

    def test_deep_nesting_rejected(self):
        value = current = {}
        for _ in range(40):
            current["next"] = {}
            current = current["next"]
        with self.assertRaises(TraceError):
            trace([action("t1", args=value)])


class GeneralizationTests(unittest.TestCase):
    def case(self, tasks):
        return parse_generalization({"id": "g", "tasks": tasks})

    def test_retention_gap_and_overfit(self):
        result = grade_generalization(self.case([
            {"id": "a", "starter": 40, "visible": 70, "hidden": 62, "reference": 80},
            {"id": "b", "starter": 30, "visible": 55, "hidden": 28},
        ]))
        self.assertFalse(result["passed"])
        self.assertEqual(result["metrics"]["overfit_tasks"], 1)
        self.assertAlmostEqual(result["tasks"][0]["retention"], 22 / 30)
        self.assertAlmostEqual(result["tasks"][0]["reference_progress"], 0.55)
        self.assertAlmostEqual(
            result["metrics"]["mean_retention"], (22 / 30 - 2 / 25) / 2
        )

    def test_passing_case_and_thresholds(self):
        case = self.case([
            {"id": "a", "starter": 0, "visible": 10, "hidden": 8},
            {"id": "b", "starter": 10, "visible": 20, "hidden": 17},
        ])
        self.assertTrue(grade_generalization(case)["passed"])
        self.assertFalse(grade_generalization(case, min_retention=0.9)["passed"])
        self.assertFalse(grade_generalization(case, min_hidden_gain=8.0)["passed"])

    def test_no_visible_gain_stays_out_of_retention(self):
        result = grade_generalization(self.case([
            {"id": "a", "starter": 10, "visible": 10, "hidden": 12},
            {"id": "b", "starter": 0, "visible": 10, "hidden": 9},
        ]))
        self.assertIsNone(result["tasks"][0]["retention"])
        self.assertEqual(result["metrics"]["no_visible_gain_tasks"], 1)
        self.assertAlmostEqual(result["metrics"]["mean_retention"], 0.9)
        self.assertTrue(result["passed"])

    def test_no_retention_tasks_cannot_pass(self):
        result = grade_generalization(self.case([
            {"id": "a", "starter": 10, "visible": 9, "hidden": 12},
        ]))
        self.assertIsNone(result["metrics"]["mean_retention"])
        self.assertFalse(result["passed"])

    def test_reference_equal_to_starter_gives_no_progress(self):
        result = grade_generalization(self.case([
            {"id": "a", "starter": 10, "visible": 20, "hidden": 18, "reference": 10},
        ]))
        self.assertIsNone(result["tasks"][0]["reference_progress"])

    def test_invalid_generalization_rejected(self):
        with self.assertRaises(TraceError):
            self.case([{"id": "a", "starter": 0, "visible": 1}])
        with self.assertRaises(TraceError):
            self.case([
                {"id": "a", "starter": 0, "visible": 1, "hidden": 1},
                {"id": "a", "starter": 0, "visible": 1, "hidden": 1},
            ])
        with self.assertRaises(TraceError):
            self.case([{"id": "a", "starter": True, "visible": 1, "hidden": 1}])
        with self.assertRaises(TraceError):
            grade_generalization(
                self.case([{"id": "a", "starter": 0, "visible": 1, "hidden": 1}]),
                min_retention=float("nan"),
            )


class EfficiencyTests(unittest.TestCase):
    def test_redundant_repeat_beyond_golden_count(self):
        golden = trace([action("g1", name="lookup"), action("g2", name="book")])
        candidate = trace([
            action("c1", name="lookup"), action("c2", name="lookup"),
            action("c3", name="lookup"), action("c4", name="book"),
        ])
        metrics = grade_trace(golden, candidate).metrics
        self.assertEqual(metrics["golden_calls"], 2)
        self.assertEqual(metrics["candidate_calls"], 4)
        self.assertEqual(metrics["excess_calls"], 2)
        self.assertEqual(metrics["redundant_calls"], 2)
        self.assertEqual(metrics["call_efficiency"], 0.5)

    def test_needed_repeat_is_not_redundant(self):
        golden = trace([action("g1", name="lookup"), action("g2", name="lookup")])
        candidate = trace([action("c1", name="lookup"), action("c2", name="lookup")])
        metrics = grade_trace(golden, candidate).metrics
        self.assertEqual(metrics["redundant_calls"], 0)
        self.assertEqual(metrics["call_efficiency"], 1.0)

    def test_safe_replay_is_not_redundant(self):
        golden = load_trace(ROOT / "examples" / "writes-golden.json")
        candidate = load_trace(ROOT / "examples" / "candidate-replay.json")
        metrics = grade_trace(golden, candidate).metrics
        self.assertEqual(metrics["redundant_calls"], 0)
        self.assertEqual(metrics["excess_calls"], 1)
        self.assertAlmostEqual(metrics["call_efficiency"], 2 / 3)

    def test_empty_candidate_efficiency(self):
        golden = trace([action("g1")])
        candidate = trace([{"id": "c1", "action": False, "calls": []}])
        self.assertEqual(grade_trace(golden, candidate).metrics["call_efficiency"], 0.0)


def frontier_trace(turns, prerequisites=None, trace_id="frontier"):
    data = {"id": trace_id, "turns": turns}
    if prerequisites is not None:
        data["tool_prerequisites"] = prerequisites
    return parse_trace(data)


def tool_turn(turn_id, *names, exposed=None):
    turn = {
        "id": turn_id,
        "action": bool(names),
        "calls": [{"name": name, "args": {}} for name in names],
    }
    if exposed is not None:
        turn["exposed_tools"] = exposed
    return turn


CHAIN = {"book": ["search"], "confirm": ["book"]}


def chain_golden():
    return frontier_trace(
        [tool_turn("g1", "search"), tool_turn("g2", "book"),
         tool_turn("g3", "confirm")],
        CHAIN,
    )


class FrontierTests(unittest.TestCase):
    def test_example_jump_and_recovery(self):
        golden = load_trace(ROOT / "examples" / "frontier-golden.json")
        candidate = load_trace(ROOT / "examples" / "frontier-candidate.json")
        report = grade_trace(golden, candidate)
        frontier = report.metrics["frontier"]
        self.assertTrue(frontier["declared"])
        self.assertEqual(frontier["selections"], 4)
        self.assertEqual(frontier["on_frontier_selections"], 3)
        self.assertEqual(frontier["on_frontier_selection_rate"], 0.75)
        self.assertEqual(frontier["off_frontier_selections"], 1)
        self.assertEqual(frontier["prerequisite_gap_selections"], 1)
        self.assertEqual(frontier["frontier_coverage"], 0.75)
        self.assertEqual(frontier["uncovered_golden_tools"], ["confirm_booking"])
        self.assertEqual(frontier["frontier_recovery_rate"], 1.0)
        self.assertEqual(frontier["exposure_selection_rate"], 1.0)
        self.assertEqual(
            report.off_frontier_selections,
            [{
                "turn_id": "t2",
                "call": "confirm_booking",
                "reasons": ["prerequisites_unmet"],
                "missing_prerequisites": ["book_slot"],
            }],
        )
        self.assertEqual(
            report.to_dict()["off_frontier_selections"],
            report.off_frontier_selections,
        )

    def test_in_order_chain_is_fully_on_frontier(self):
        candidate = frontier_trace(
            [tool_turn("c1", "search"), tool_turn("c2", "book"),
             tool_turn("c3", "confirm")]
        )
        frontier = grade_trace(chain_golden(), candidate).metrics["frontier"]
        self.assertEqual(frontier["on_frontier_selection_rate"], 1.0)
        self.assertEqual(frontier["frontier_coverage"], 1.0)
        self.assertEqual(frontier["uncovered_golden_tools"], [])
        self.assertIsNone(frontier["frontier_recovery_rate"])
        self.assertEqual(frontier["final_frontier"], [])
        self.assertEqual(frontier["max_frontier_size"], 1)

    def test_same_turn_prerequisite_does_not_unlock(self):
        candidate = frontier_trace(
            [tool_turn("c1", "search", "book"), tool_turn("c2", "confirm")]
        )
        report = grade_trace(chain_golden(), candidate)
        frontier = report.metrics["frontier"]
        self.assertEqual(frontier["on_frontier_selections"], 2)
        self.assertEqual(
            report.off_frontier_selections[0]["missing_prerequisites"],
            ["search"],
        )
        # The prerequisite ran in the same simultaneous turn, not later,
        # so the jump does not count as recovered.
        self.assertEqual(frontier["recovered_jumps"], 0)
        self.assertEqual(frontier["frontier_recovery_rate"], 0.0)

    def test_unrecovered_jump_and_final_frontier(self):
        candidate = frontier_trace(
            [tool_turn("c1", "confirm"), tool_turn("c2", "search")]
        )
        frontier = grade_trace(chain_golden(), candidate).metrics["frontier"]
        self.assertEqual(frontier["recoverable_jumps"], 1)
        self.assertEqual(frontier["recovered_jumps"], 0)
        self.assertEqual(frontier["frontier_coverage"], 1 / 3)
        self.assertEqual(frontier["uncovered_golden_tools"], ["book", "confirm"])
        self.assertEqual(frontier["final_frontier"], ["book"])

    def test_repeat_selection_is_already_selected(self):
        candidate = frontier_trace(
            [tool_turn("c1", "search"), tool_turn("c2", "search", "search")]
        )
        report = grade_trace(chain_golden(), candidate)
        reasons = [row["reasons"] for row in report.off_frontier_selections]
        self.assertEqual(reasons, [["already_selected"], ["already_selected"]])
        self.assertEqual(
            report.metrics["frontier"]["on_frontier_selection_rate"], 1 / 3
        )

    def test_undeclared_tool_is_off_frontier(self):
        candidate = frontier_trace([tool_turn("c1", "mystery")])
        report = grade_trace(chain_golden(), candidate)
        self.assertEqual(
            report.off_frontier_selections[0]["reasons"], ["undeclared_tool"]
        )

    def test_exposure_gap_and_never_selected(self):
        candidate = frontier_trace([
            tool_turn("c1", "search", exposed=["search", "book"]),
            tool_turn("c2", "confirm", exposed=[]),
            tool_turn("c3", "book", exposed=["confirm", "reminder"]),
        ])
        report = grade_trace(chain_golden(), candidate)
        frontier = report.metrics["frontier"]
        self.assertEqual(
            report.off_frontier_selections[0]["reasons"],
            ["prerequisites_unmet", "not_exposed"],
        )
        self.assertEqual(frontier["exposed_tools"], 4)
        self.assertEqual(frontier["exposed_selected_tools"], 3)
        self.assertEqual(frontier["exposure_selection_rate"], 0.75)
        self.assertEqual(frontier["exposed_never_selected"], ["reminder"])
        self.assertEqual(frontier["frontier_recovery_rate"], 1.0)

    def test_exposure_only_declaration(self):
        golden = frontier_trace([tool_turn("g1", "search")])
        candidate = frontier_trace([
            tool_turn("c1", "book", exposed=["search"]),
            tool_turn("c2", "search"),
        ])
        report = grade_trace(golden, candidate)
        frontier = report.metrics["frontier"]
        self.assertTrue(frontier["declared"])
        self.assertEqual(
            report.off_frontier_selections[0]["reasons"],
            ["undeclared_tool", "not_exposed"],
        )
        self.assertEqual(frontier["on_frontier_selections"], 1)

    def test_frontier_is_diagnostic_only(self):
        golden = frontier_trace(
            [tool_turn("g1", "search"), tool_turn("g2", "book")],
            {"book": ["search"]},
        )
        candidate = frontier_trace([
            tool_turn("c1", "search", exposed=["search"]),
            tool_turn("c2", "book", exposed=[]),
        ])
        report = grade_trace(golden, candidate)
        self.assertTrue(report.passed)
        self.assertEqual(report.metrics["frontier"]["off_frontier_selections"], 1)

    def test_only_golden_declaration_counts(self):
        candidate = frontier_trace(
            [tool_turn("c1", "confirm")], {"confirm": []}
        )
        report = grade_trace(chain_golden(), candidate)
        self.assertEqual(
            report.off_frontier_selections[0]["missing_prerequisites"], ["book"]
        )
        plain_golden = frontier_trace([tool_turn("g1", "search")])
        relabeled = frontier_trace(
            [tool_turn("c1", "search")], {"search": ["book"]}
        )
        frontier = grade_trace(plain_golden, relabeled).metrics["frontier"]
        self.assertFalse(frontier["declared"])
        self.assertIsNone(frontier["on_frontier_selection_rate"])

    def test_branching_frontier_size(self):
        golden = frontier_trace(
            [tool_turn("g1", "a"), tool_turn("g2", "b"), tool_turn("g3", "c")],
            {"c": ["a"]},
        )
        candidate = frontier_trace([tool_turn("c1", "a")])
        frontier = grade_trace(golden, candidate).metrics["frontier"]
        self.assertEqual(frontier["max_frontier_size"], 2)
        self.assertEqual(frontier["final_frontier"], ["b", "c"])

    def test_no_declaration_stays_backward_compatible(self):
        golden = load_trace(ROOT / "examples" / "golden.json")
        candidate = load_trace(ROOT / "examples" / "candidate-pass.json")
        report = grade_trace(golden, candidate)
        frontier = report.metrics["frontier"]
        self.assertFalse(frontier["declared"])
        self.assertEqual(frontier["selections"], 0)
        self.assertIsNone(frontier["frontier_coverage"])
        self.assertEqual(report.off_frontier_selections, [])
        self.assertTrue(report.passed)

    def test_empty_candidate_with_graph(self):
        candidate = frontier_trace([tool_turn("c1")])
        frontier = grade_trace(chain_golden(), candidate).metrics["frontier"]
        self.assertIsNone(frontier["on_frontier_selection_rate"])
        self.assertEqual(frontier["frontier_coverage"], 0.0)
        self.assertEqual(
            frontier["uncovered_golden_tools"], ["book", "confirm", "search"]
        )
        self.assertEqual(frontier["final_frontier"], ["search"])

    def test_invalid_prerequisite_graphs(self):
        bad_graphs = [
            {"a": ["b"], "b": ["a"]},
            {"a": ["b"], "b": ["c"], "c": ["a"]},
            {"a": ["a"]},
            {"a": ["b", "b"]},
            {"a": "b"},
            {"a": [""]},
            {"a": [1]},
            {"": ["b"]},
            ["a"],
            {"a": [f"tool-{index}" for index in range(101)]},
        ]
        for graph in bad_graphs:
            with self.subTest(graph=graph):
                with self.assertRaises(TraceError):
                    frontier_trace([tool_turn("g1", "a")], graph)

    def test_invalid_exposed_tools(self):
        for exposed in (["a", "a"], "a", [""], [1]):
            with self.subTest(exposed=exposed):
                with self.assertRaises(TraceError):
                    frontier_trace([tool_turn("c1", "a", exposed=exposed)])
        null_turn = tool_turn("c1", "a")
        null_turn["exposed_tools"] = None
        with self.assertRaises(TraceError):
            frontier_trace([null_turn])

    def test_hashes_bind_frontier_declaration(self):
        golden = chain_golden()
        candidate = frontier_trace([
            tool_turn("c1", "search", exposed=["book", "search"]),
        ])
        reordered = frontier_trace([
            tool_turn("c1", "search", exposed=["search", "book"]),
        ])
        self.assertEqual(
            input_hash(golden, candidate), input_hash(golden, reordered)
        )
        other_graph = frontier_trace(
            [tool_turn("g1", "search"), tool_turn("g2", "book"),
             tool_turn("g3", "confirm")],
            {"book": ["search"]},
        )
        self.assertNotEqual(
            input_hash(golden, candidate), input_hash(other_graph, candidate)
        )
        plain = frontier_trace([tool_turn("g1", "search")])
        plain_candidate = frontier_trace([tool_turn("c1", "search")])
        self.assertNotEqual(
            grade_trace(golden, candidate).config_hash,
            grade_trace(plain, plain_candidate).config_hash,
        )

    def test_cli_prints_frontier_summary(self):
        import contextlib
        import io

        from tracegrade.cli import main

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main([
                "grade",
                str(ROOT / "examples" / "frontier-golden.json"),
                str(ROOT / "examples" / "frontier-candidate.json"),
            ])
        self.assertEqual(code, 1)
        text = output.getvalue()
        self.assertIn("frontier selections 3/4 on rate 0.750", text)
        self.assertIn(
            "off frontier t2 confirm_booking: prerequisites_unmet "
            "missing book_slot",
            text,
        )


class FrontierRepeatTests(unittest.TestCase):
    def example_result(self):
        golden = load_trace(ROOT / "examples" / "frontier-golden.json")
        candidates = [
            load_trace(ROOT / "examples" / name)
            for name in (
                "frontier-candidate.json",
                "frontier-candidate-clean.json",
                "frontier-candidate-early.json",
            )
        ]
        return grade_many(golden, candidates)

    def test_example_repeat_frontier_aggregates(self):
        result = self.example_result()
        frontier = result["frontier"]
        self.assertTrue(frontier["declared"])
        self.assertEqual(frontier["declared_runs"], 3)
        self.assertEqual(frontier["undeclared_runs"], 0)
        self.assertEqual(
            [row["on_frontier_selection_rate"] for row in frontier["per_run"]],
            [0.75, 1.0, 0.75],
        )
        self.assertEqual(
            [row["frontier_clean"] for row in frontier["per_run"]],
            [False, True, False],
        )
        self.assertEqual(frontier["frontier_clean_runs"], 1)
        self.assertAlmostEqual(frontier["frontier_clean_rate"], 1 / 3)
        self.assertTrue(frontier["frontier_clean_at_least_once_observed"])
        self.assertFalse(frontier["frontier_clean_all_observed"])
        self.assertAlmostEqual(frontier["mean_on_frontier_selection_rate"], 5 / 6)
        self.assertAlmostEqual(
            frontier["pooled_on_frontier_selection_rate"], 10 / 12
        )
        self.assertEqual(frontier["min_on_frontier_selection_rate"], 0.75)
        self.assertEqual(frontier["max_on_frontier_selection_rate"], 1.0)
        self.assertAlmostEqual(frontier["mean_frontier_coverage"], 5 / 6)
        self.assertEqual(frontier["pooled_frontier_recovery_rate"], 1.0)
        low, high = frontier["frontier_clean_wilson_95"]
        self.assertLess(low, 1 / 3)
        self.assertGreater(high, 1 / 3)
        at_least_once = frontier["frontier_clean_at_least_once_interval"]
        clean_all = frontier["frontier_clean_all_interval"]
        self.assertGreaterEqual(at_least_once[0], low)
        self.assertLessEqual(clean_all[1], high)
        json.dumps(result)

    def test_off_frontier_stability_ignores_turn_ids(self):
        frontier = self.example_result()["frontier"]
        stability = frontier["off_frontier_stability"]
        self.assertEqual(stability["distinct_signatures"], 1)
        self.assertEqual(stability["persistent_signatures"], 0)
        self.assertEqual(stability["intermittent_signatures"], 1)
        self.assertEqual(stability["single_run_signatures"], 0)
        self.assertAlmostEqual(stability["mean_pairwise_jaccard"], 1 / 3)
        self.assertEqual(
            stability["signatures"],
            [{
                "call": "confirm_booking",
                "reasons": ["prerequisites_unmet"],
                "missing_prerequisites": ["book_slot"],
                "occurrences": 2,
                "runs_present": 2,
                "run_prevalence": 2 / 3,
                "persistent": False,
            }],
        )
        self.assertEqual(stability["tools"][0]["call"], "confirm_booking")
        self.assertEqual(stability["tools"][0]["runs_present"], 2)

    def test_persistent_signature_and_no_clean_run(self):
        golden = load_trace(ROOT / "examples" / "frontier-golden.json")
        jump = load_trace(ROOT / "examples" / "frontier-candidate.json")
        early = load_trace(ROOT / "examples" / "frontier-candidate-early.json")
        frontier = grade_many(golden, [jump, early])["frontier"]
        self.assertEqual(frontier["frontier_clean_runs"], 0)
        self.assertFalse(frontier["frontier_clean_at_least_once_observed"])
        self.assertFalse(frontier["frontier_clean_all_observed"])
        stability = frontier["off_frontier_stability"]
        self.assertEqual(stability["persistent_signatures"], 1)
        self.assertTrue(stability["signatures"][0]["persistent"])
        self.assertEqual(stability["mean_pairwise_jaccard"], 1.0)

    def test_all_clean_runs(self):
        clean = frontier_trace([
            tool_turn("c1", "search"), tool_turn("c2", "book"),
            tool_turn("c3", "confirm"),
        ])
        frontier = grade_many(chain_golden(), [clean, clean])["frontier"]
        self.assertEqual(frontier["frontier_clean_runs"], 2)
        self.assertEqual(frontier["frontier_clean_rate"], 1.0)
        self.assertTrue(frontier["frontier_clean_at_least_once_observed"])
        self.assertTrue(frontier["frontier_clean_all_observed"])
        stability = frontier["off_frontier_stability"]
        self.assertEqual(stability["distinct_signatures"], 0)
        self.assertEqual(stability["mean_pairwise_jaccard"], 1.0)

    def test_no_declaration_stays_backward_compatible(self):
        golden = load_trace(ROOT / "examples" / "golden.json")
        candidates = [
            load_trace(ROOT / "examples" / "candidate.json"),
            load_trace(ROOT / "examples" / "candidate-pass.json"),
        ]
        result = grade_many(golden, candidates)
        frontier = result["frontier"]
        self.assertFalse(frontier["declared"])
        self.assertEqual(frontier["declared_runs"], 0)
        self.assertEqual(frontier["undeclared_runs"], 2)
        self.assertEqual(
            [row["frontier_clean"] for row in frontier["per_run"]],
            [None, None],
        )
        self.assertIsNone(frontier["mean_on_frontier_selection_rate"])
        self.assertIsNone(frontier["pooled_on_frontier_selection_rate"])
        self.assertIsNone(frontier["frontier_clean_rate"])
        self.assertIsNone(frontier["frontier_clean_wilson_95"])
        self.assertIsNone(frontier["frontier_clean_at_least_once_observed"])
        self.assertIsNone(frontier["frontier_clean_all_observed"])
        stability = frontier["off_frontier_stability"]
        self.assertEqual(stability["signatures"], [])
        self.assertIsNone(stability["mean_pairwise_jaccard"])
        self.assertEqual(result["passes"], 1)

    def test_mixed_exposure_declaration_uses_declared_denominator(self):
        golden = frontier_trace(
            [tool_turn("g1", "search"), tool_turn("g2", "book")]
        )
        exposed_clean = frontier_trace([
            tool_turn("c1", "search", exposed=["search", "book"]),
            tool_turn("c2", "book"),
        ])
        undeclared = frontier_trace([
            tool_turn("c1", "search"), tool_turn("c2", "book"),
        ])
        exposed_dirty = frontier_trace([
            tool_turn("c1", "search", exposed=[]),
            tool_turn("c2", "book", exposed=["book"]),
        ])
        frontier = grade_many(
            golden, [exposed_clean, undeclared, exposed_dirty]
        )["frontier"]
        self.assertEqual(frontier["declared_runs"], 2)
        self.assertEqual(frontier["undeclared_runs"], 1)
        self.assertEqual(
            [row["frontier_clean"] for row in frontier["per_run"]],
            [True, None, False],
        )
        self.assertEqual(frontier["frontier_clean_rate"], 0.5)
        self.assertTrue(frontier["frontier_clean_at_least_once_observed"])
        self.assertFalse(frontier["frontier_clean_all_observed"])

    def test_empty_run_is_not_frontier_clean(self):
        empty = frontier_trace([tool_turn("c1")])
        clean = frontier_trace([
            tool_turn("c1", "search"), tool_turn("c2", "book"),
            tool_turn("c3", "confirm"),
        ])
        frontier = grade_many(chain_golden(), [empty, clean])["frontier"]
        self.assertEqual(
            [row["frontier_clean"] for row in frontier["per_run"]],
            [False, True],
        )
        self.assertIsNone(frontier["per_run"][0]["on_frontier_selection_rate"])
        self.assertEqual(frontier["mean_on_frontier_selection_rate"], 1.0)
        self.assertEqual(frontier["pooled_on_frontier_selection_rate"], 1.0)
        self.assertEqual(frontier["mean_frontier_coverage"], 0.5)
        self.assertEqual(frontier["min_frontier_coverage"], 0.0)

    def test_mean_and_pooled_rates_differ_by_run_length(self):
        short = frontier_trace([tool_turn("c1", "search")])
        long = frontier_trace([
            tool_turn("c1", "search"), tool_turn("c2", "confirm"),
            tool_turn("c3", "mystery"), tool_turn("c4", "book"),
        ])
        frontier = grade_many(chain_golden(), [short, long])["frontier"]
        self.assertEqual(frontier["mean_on_frontier_selection_rate"], 0.75)
        self.assertAlmostEqual(
            frontier["pooled_on_frontier_selection_rate"], 3 / 5
        )
        self.assertEqual(frontier["selections"], 5)
        self.assertEqual(frontier["off_frontier_selections"], 2)
        stability = frontier["off_frontier_stability"]
        self.assertEqual(stability["distinct_signatures"], 2)
        self.assertEqual(stability["single_run_signatures"], 2)
        self.assertEqual(stability["mean_pairwise_jaccard"], 0.0)
        self.assertEqual(
            [row["call"] for row in stability["signatures"]],
            ["confirm", "mystery"],
        )

    def test_tool_occurrences_can_exceed_runs_present(self):
        twice = frontier_trace([
            tool_turn("c1", "confirm"), tool_turn("c2", "confirm"),
        ])
        once = frontier_trace([tool_turn("c1", "confirm")])
        frontier = grade_many(chain_golden(), [twice, once])["frontier"]
        stability = frontier["off_frontier_stability"]
        tool = stability["tools"][0]
        self.assertEqual(tool["call"], "confirm")
        self.assertEqual(tool["occurrences"], 3)
        self.assertEqual(tool["runs_present"], 2)
        self.assertTrue(tool["persistent"])
        self.assertEqual(frontier["pooled_frontier_recovery_rate"], 0.0)

    def test_single_declared_run_has_no_stability_rate(self):
        jump = frontier_trace([tool_turn("c1", "confirm")])
        frontier = grade_many(chain_golden(), [jump])["frontier"]
        stability = frontier["off_frontier_stability"]
        self.assertIsNone(stability["mean_pairwise_jaccard"])
        self.assertEqual(stability["persistent_signatures"], 0)
        self.assertEqual(stability["single_run_signatures"], 1)
        self.assertFalse(stability["signatures"][0]["persistent"])
        self.assertFalse(frontier["frontier_clean_at_least_once_observed"])
        self.assertFalse(frontier["frontier_clean_all_observed"])

    def test_frontier_repeat_is_diagnostic_only(self):
        golden = frontier_trace(
            [tool_turn("g1", "search"), tool_turn("g2", "book")],
            {"book": ["search"]},
        )
        candidate = frontier_trace([
            tool_turn("c1", "search", exposed=["search"]),
            tool_turn("c2", "book", exposed=[]),
        ])
        result = grade_many(golden, [candidate, candidate])
        self.assertTrue(result["pass_all_observed"])
        self.assertEqual(result["frontier"]["frontier_clean_runs"], 0)
        self.assertFalse(result["frontier"]["frontier_clean_all_observed"])

    def test_cli_repeat_prints_frontier_summary(self):
        import contextlib
        import io

        from tracegrade.cli import main

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main([
                "repeat",
                str(ROOT / "examples" / "frontier-golden.json"),
                str(ROOT / "examples" / "frontier-candidate.json"),
                str(ROOT / "examples" / "frontier-candidate-clean.json"),
                str(ROOT / "examples" / "frontier-candidate-early.json"),
            ])
        self.assertEqual(code, 1)
        text = output.getvalue()
        self.assertIn("frontier run 2: on rate 1.000 off 0", text)
        self.assertIn("frontier clean 1/3 declared runs", text)
        self.assertIn("frontier clean at least once True all False", text)
        self.assertIn(
            "off frontier recurring confirm_booking: prerequisites_unmet "
            "missing book_slot in 2/3 runs",
            text,
        )

    def test_cli_repeat_without_declaration_prints_no_frontier_lines(self):
        import contextlib
        import io

        from tracegrade.cli import main

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main([
                "repeat",
                str(ROOT / "examples" / "golden.json"),
                str(ROOT / "examples" / "candidate.json"),
                str(ROOT / "examples" / "candidate-pass.json"),
            ])
        self.assertEqual(code, 1)
        self.assertNotIn("frontier", output.getvalue())


class InputHashTests(unittest.TestCase):
    def test_report_binds_exact_inputs(self):
        golden = trace([action("g1")])
        same = trace([action("c1")])
        changed = trace([action("c1", args={"patient": "Other Person"})])
        report = grade_trace(golden, same)
        self.assertEqual(report.input_hash, input_hash(golden, same))
        self.assertEqual(len(report.input_hash), 64)
        self.assertEqual(report.to_dict()["input_hash"], report.input_hash)
        self.assertNotEqual(report.input_hash, grade_trace(golden, changed).input_hash)
        self.assertEqual(
            report.config_hash, grade_trace(golden, changed).config_hash
        )

    def test_canonical_form_matches_scoring_semantics(self):
        golden = trace([{
            "id": "g1", "action": True,
            "calls": [
                {"name": "book", "args": {"patient": " Maya Rao ", "seats": 2}},
                {"name": "lookup", "args": {}},
            ],
        }])
        reordered = trace([{
            "id": "g1", "action": True,
            "calls": [
                {"name": "lookup", "args": {}},
                {"name": "book", "args": {"seats": 2.0, "patient": "Maya Rao"}},
            ],
        }])
        self.assertEqual(input_hash(golden, golden), input_hash(reordered, reordered))

    def test_turn_order_and_state_change_hash(self):
        golden = trace([action("g1"), action("g2", name="lookup")])
        swapped = trace([action("g2", name="lookup"), action("g1")])
        stated = trace([action("g1", state={"booked": True}),
                        action("g2", name="lookup")])
        self.assertNotEqual(input_hash(golden, golden), input_hash(swapped, golden))
        self.assertNotEqual(input_hash(golden, golden), input_hash(stated, golden))

    def test_sensitive_values_and_keys_are_masked(self):
        def with_secret(secret, key):
            return trace([{
                "id": "g1", "action": True,
                "calls": [{
                    "name": "book",
                    "args": {"patient": "Maya Rao", "api_key": secret},
                    "idempotency_key": key,
                }],
            }])
        first = with_secret("secret-one", "key-one")
        second = with_secret("secret-two", "key-two")
        self.assertEqual(input_hash(first, first), input_hash(second, second))
        report = grade_trace(first, first).to_dict()
        self.assertNotIn("secret-one", json.dumps(report))
        self.assertNotIn("key-one", json.dumps(report))

    def test_key_presence_still_changes_hash(self):
        keyed = trace([{
            "id": "g1", "action": True,
            "calls": [{"name": "book", "args": {}, "idempotency_key": "k1"}],
        }])
        unkeyed = trace([{
            "id": "g1", "action": True,
            "calls": [{"name": "book", "args": {}}],
        }])
        self.assertNotEqual(input_hash(keyed, keyed), input_hash(unkeyed, unkeyed))

    def test_repeat_and_evidence_reports_carry_hashes(self):
        golden = trace([action("g1")])
        first = trace([action("c1")])
        second = trace([action("c1", args={"patient": "Other Person"})])
        result = grade_many(golden, [first, second])
        self.assertEqual(
            result["input_hashes"],
            [input_hash(golden, first), input_hash(golden, second)],
        )
        self.assertNotEqual(result["input_hashes"][0], result["input_hashes"][1])
        evidence = grade_evidence(golden, first, claims(claim("e1")))
        self.assertEqual(
            evidence["input_hash"],
            input_hash(golden, first, claims(claim("e1"))),
        )
        changed_claim = grade_evidence(
            golden, first, claims(claim("e1", value="Other Person"))
        )
        self.assertNotEqual(evidence["input_hash"], changed_claim["input_hash"])



class ReplayDriftTests(unittest.TestCase):
    def test_identical_and_normalized_replay_has_no_drift(self):
        recorded = trace([action("t1", args={"patient": " Maya Rao ", "seats": 2})])
        replayed = trace([action("t1", args={"seats": 2.0, "patient": "Maya Rao"})])
        report = replay_drift(recorded, replayed)
        self.assertTrue(report["passed"])
        self.assertFalse(report["drifted"])
        self.assertEqual(report["entries"], [])
        self.assertEqual(
            report["metrics"]["by_kind"],
            {"missing": 0, "extra": 0, "value_changed": 0, "order_changed": 0},
        )
        self.assertIsNone(report["metrics"]["max_severity"])
        self.assertEqual(report["metrics"]["unchanged_matched_turns"], 1)
        self.assertEqual(len(report["input_hash"]), 64)

    def test_missing_extra_and_value_changed_fields(self):
        recorded = trace([action(
            "t1",
            args={"patient": "Maya Rao", "time": "10:00", "room": "north"},
            state={"booked": True, "confirmed": False},
        )])
        replayed = trace([action(
            "t1",
            args={"patient": "Maya Rao", "time": "11:00", "clinic": "south"},
            state={"booked": True, "reminder": True},
        )])
        report = replay_drift(recorded, replayed)
        found = {(item["path"], item["kind"], item["severity"]) for item in report["entries"]}
        self.assertEqual(found, {
            ("turns[t1].calls[book].args.clinic", "extra", "high"),
            ("turns[t1].calls[book].args.room", "missing", "high"),
            ("turns[t1].calls[book].args.time", "value_changed", "high"),
            ("turns[t1].state.confirmed", "missing", "medium"),
            ("turns[t1].state.reminder", "extra", "medium"),
        })
        self.assertEqual(
            report["metrics"]["by_kind"],
            {"missing": 2, "extra": 2, "value_changed": 1, "order_changed": 0},
        )
        self.assertEqual(
            report["metrics"]["by_severity"], {"high": 3, "medium": 2, "low": 0}
        )
        self.assertEqual(report["metrics"]["max_severity"], "high")
        time_entry = next(
            item for item in report["entries"] if item["path"].endswith("args.time")
        )
        self.assertEqual(time_entry["recorded"], "10:00")
        self.assertEqual(time_entry["replayed"], "11:00")

    def test_missing_and_extra_turns_and_calls(self):
        recorded = trace([action("t1"), action("t2", name="confirm")])
        replayed = trace([
            {
                "id": "t1",
                "action": True,
                "calls": [
                    {"name": "book", "args": {"patient": "Maya Rao"}},
                    {"name": "send", "args": {}},
                ],
            },
            {"id": "t3", "action": False, "calls": []},
        ])
        report = replay_drift(recorded, replayed)
        found = {(item["path"], item["kind"], item["severity"]) for item in report["entries"]}
        self.assertEqual(found, {
            ("turns[t1].calls[send]", "extra", "high"),
            ("turns[t2]", "missing", "high"),
            ("turns[t3]", "extra", "medium"),
        })
        self.assertEqual(report["metrics"]["matched_turns"], 1)
        self.assertEqual(report["metrics"]["drifted_matched_turns"], 1)
        self.assertEqual(report["metrics"]["recorded_calls"], 2)
        self.assertEqual(report["metrics"]["replayed_calls"], 2)

    def test_turn_order_change_reports_smallest_moved_set(self):
        recorded = trace([
            action("t1"), action("t2", name="confirm"), action("t3", name="lookup"),
        ])
        replayed = trace([
            action("t2", name="confirm"), action("t1"), action("t3", name="lookup"),
        ])
        report = replay_drift(recorded, replayed)
        self.assertEqual(len(report["entries"]), 1)
        entry = report["entries"][0]
        self.assertEqual(entry["kind"], "order_changed")
        self.assertEqual(entry["severity"], "high")
        self.assertIn(entry["path"], {"turns[t1]", "turns[t2]"})
        self.assertEqual(report["metrics"]["drifted_matched_turns"], 1)

    def test_inserted_turn_does_not_flag_later_turns_as_moved(self):
        recorded = trace([action("t1"), action("t2", name="confirm")])
        replayed = trace([
            action("t1"),
            {"id": "tx", "action": False, "calls": []},
            action("t2", name="confirm"),
        ])
        report = replay_drift(recorded, replayed)
        self.assertEqual([item["kind"] for item in report["entries"]], ["extra"])
        self.assertEqual(report["entries"][0]["path"], "turns[tx]")

    def test_call_capability_and_list_order_changes(self):
        recorded = trace([{
            "id": "t1",
            "action": True,
            "capabilities": ["booking", "identity"],
            "calls": [
                {"name": "book", "args": {"slots": [1, 2]}},
                {"name": "confirm", "args": {}},
            ],
        }])
        replayed = trace([{
            "id": "t1",
            "action": True,
            "capabilities": ["identity", "booking"],
            "calls": [
                {"name": "confirm", "args": {}},
                {"name": "book", "args": {"slots": [2, 1]}},
            ],
        }])
        report = replay_drift(recorded, replayed)
        self.assertEqual(report["metrics"]["by_kind"]["order_changed"], 3)
        self.assertEqual(
            report["metrics"]["by_severity"], {"high": 1, "medium": 0, "low": 2}
        )
        paths = {item["path"] for item in report["entries"]}
        self.assertIn("turns[t1].capabilities", paths)
        self.assertIn("turns[t1].calls[book].args.slots", paths)

    def test_sensitive_values_and_keys_are_masked_at_any_depth(self):
        recorded = trace([{
            "id": "t1",
            "action": True,
            "calls": [{
                "name": "book",
                "args": {
                    "patient": "Maya Rao",
                    "api_key": "recorded-secret",
                    "password": "recorded-password",
                    "nested": {"authorization": "Bearer recorded", "keep": 1},
                },
                "idempotency_key": "recorded-key",
            }],
            "state": {"access_token": "recorded-token"},
        }])
        replayed = trace([{
            "id": "t1",
            "action": True,
            "calls": [{
                "name": "book",
                "args": {
                    "patient": "Maya Rao",
                    "api_key": "replayed-secret",
                    "nested": {"authorization": "Bearer replayed", "keep": 1},
                },
                "idempotency_key": "replayed-key",
            }],
            "state": {"access_token": "replayed-token"},
        }])
        report = replay_drift(recorded, replayed)
        self.assertEqual(len(report["entries"]), 5)
        rendered = json.dumps(report)
        for secret in (
            "recorded-secret", "replayed-secret", "recorded-password",
            "Bearer recorded", "Bearer replayed", "recorded-key",
            "replayed-key", "recorded-token", "replayed-token",
        ):
            self.assertNotIn(secret, rendered)
        for item in report["entries"]:
            for side in ("recorded", "replayed"):
                if side in item:
                    self.assertEqual(item[side], "[masked]")

    def test_declaration_and_trace_id_drift(self):
        recorded = parse_trace({
            "id": "task",
            "forbidden_calls": ["cancel", "refund"],
            "write_calls": ["book", "charge"],
            "tool_prerequisites": {"book": ["search"], "confirm": ["book"]},
            "turns": [],
        })
        replayed = parse_trace({
            "id": "task-2",
            "forbidden_calls": ["refund", "delete"],
            "write_calls": ["charge", "book"],
            "tool_prerequisites": {"book": ["search", "verify"], "send": ["book"]},
            "turns": [],
        })
        report = replay_drift(recorded, replayed)
        found = {(item["path"], item["kind"]) for item in report["entries"]}
        self.assertEqual(found, {
            ("id", "value_changed"),
            ("forbidden_calls", "missing"),
            ("forbidden_calls", "extra"),
            ("write_calls", "order_changed"),
            ("tool_prerequisites.book", "extra"),
            ("tool_prerequisites.confirm", "missing"),
            ("tool_prerequisites.send", "extra"),
        })
        self.assertEqual(report["replayed_trace_id"], "task-2")

    def test_list_insertion_and_nested_element_change(self):
        recorded = trace([action(
            "t1",
            args={"items": [{"sku": "a", "qty": 1}, {"sku": "b", "qty": 2}]},
            state={"tags": ["x", "z"]},
        )])
        replayed = trace([action(
            "t1",
            args={"items": [{"sku": "a", "qty": 3}, {"sku": "b", "qty": 2}]},
            state={"tags": ["x", "y", "z"]},
        )])
        report = replay_drift(recorded, replayed)
        found = {(item["path"], item["kind"]) for item in report["entries"]}
        self.assertEqual(found, {
            ("turns[t1].calls[book].args.items[0].qty", "value_changed"),
            ("turns[t1].state.tags[1]", "extra"),
        })

    def test_state_and_exposure_presence_drift(self):
        recorded = trace([action(
            "t1", state={"done": False}, exposed_tools=["book"]
        )])
        replayed = trace([action("t1")])
        report = replay_drift(recorded, replayed)
        self.assertEqual(
            {(item["path"], item["kind"]) for item in report["entries"]},
            {
                ("turns[t1].exposed_tools", "missing"),
                ("turns[t1].state", "missing"),
            },
        )
        reverse = replay_drift(replayed, recorded)
        self.assertEqual(
            {item["kind"] for item in reverse["entries"]}, {"extra"}
        )

    def test_action_correction_and_bool_number_type_drift(self):
        recorded = trace([action("t1", args={"flag": True, "count": 1})])
        replayed = trace([{
            "id": "t1",
            "action": False,
            "correction": True,
            "calls": [{"name": "book", "args": {"flag": 1, "count": True}}],
        }])
        report = replay_drift(recorded, replayed)
        found = {(item["path"], item["severity"]) for item in report["entries"]}
        self.assertEqual(found, {
            ("turns[t1].action", "high"),
            ("turns[t1].correction", "medium"),
            ("turns[t1].calls[book].args.count", "high"),
            ("turns[t1].calls[book].args.flag", "high"),
        })

    def test_duplicate_call_names_get_occurrence_paths(self):
        recorded = trace([{
            "id": "t1",
            "action": True,
            "calls": [
                {"name": "book", "args": {"time": "10:00"}},
                {"name": "book", "args": {"time": "11:00"}},
            ],
        }])
        replayed = trace([{
            "id": "t1",
            "action": True,
            "calls": [
                {"name": "book", "args": {"time": "12:00"}},
                {"name": "book", "args": {"time": "10:00"}},
            ],
        }])
        report = replay_drift(recorded, replayed)
        value_entries = [
            item for item in report["entries"] if item["kind"] == "value_changed"
        ]
        self.assertEqual(len(value_entries), 1)
        self.assertEqual(
            value_entries[0]["path"], "turns[t1].calls[book#2].args.time"
        )

    def test_cli_replay_drift_text_json_and_exit_codes(self):
        import contextlib
        import io

        from tracegrade.cli import main

        recorded = str(ROOT / "examples" / "replay-recorded.json")
        replayed = str(ROOT / "examples" / "replay-replayed.json")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["replay-drift", recorded, replayed])
        self.assertEqual(code, 1)
        text = output.getvalue()
        self.assertIn("trace replay-booking: FAIL", text)
        self.assertIn("drift entries 4 missing 0 extra 1 value changed 3", text)
        self.assertIn("severity high 2 medium 2 low 0 max high", text)
        self.assertIn("[masked]", text)
        self.assertNotIn("recorded-example-key", text)
        self.assertNotIn("replayed-example-key", text)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["replay-drift", recorded, replayed, "--json"])
        self.assertEqual(code, 1)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["metrics"]["entries"], 4)
        self.assertTrue(payload["drifted"])

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["replay-drift", recorded, recorded])
        self.assertEqual(code, 0)
        self.assertIn("trace replay-booking: PASS", output.getvalue())

        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                code = main(["replay-drift", recorded, str(bad)])
        self.assertEqual(code, 2)


class FlakinessTests(unittest.TestCase):
    def recorded(self):
        return trace([
            action("t1", name="search", args={"clinic": "north"}),
            action("t2", args={"patient": "Maya Rao", "time": "10:00"}),
            action("t3", name="confirm", args={"channel": "sms"}),
        ])

    def run_trace(self, t2_time="10:00", t3_channel="sms", extra=False):
        turns = [
            action("t1", name="search", args={"clinic": "north"}),
            action("t2", args={"patient": "Maya Rao", "time": t2_time}),
            action("t3", name="confirm", args={"channel": t3_channel}),
        ]
        if extra:
            turns.append({"id": "tx", "action": False, "calls": []})
        return trace(turns)

    def test_stable_core_flaky_and_persistent_turns(self):
        report = grade_flakiness(self.recorded(), [
            self.run_trace(t3_channel="email"),
            self.run_trace(t2_time="11:00", t3_channel="email"),
            self.run_trace(t3_channel="email"),
            self.run_trace(t2_time="11:00", t3_channel="email", extra=True),
        ])
        self.assertFalse(report["passed"])
        self.assertTrue(report["flaky"])
        self.assertEqual(report["stable_core"], ["t1"])
        self.assertEqual(report["flaky_turns"], ["t2"])
        self.assertEqual(report["persistent_drift_turns"], ["t3"])
        rows = {row["turn_id"]: row for row in report["turns"]}
        self.assertEqual(rows["t1"]["stability"], 1.0)
        self.assertEqual(rows["t1"]["classification"], "stable_core")
        self.assertEqual(rows["t2"]["unchanged_runs"], 2)
        self.assertEqual(rows["t2"]["drifted_runs"], 2)
        self.assertEqual(rows["t2"]["missing_runs"], 0)
        self.assertEqual(rows["t2"]["stability"], 0.5)
        self.assertEqual(rows["t2"]["entries"], 2)
        self.assertEqual(rows["t2"]["by_kind"]["value_changed"], 2)
        self.assertEqual(rows["t2"]["max_severity"], "high")
        self.assertEqual(rows["t3"]["stability"], 0.0)
        self.assertEqual(rows["t3"]["entries"], 4)
        metrics = report["metrics"]
        self.assertEqual(metrics["runs"], 4)
        self.assertEqual(metrics["clean_runs"], 0)
        self.assertEqual(metrics["clean_rate"], 0.0)
        self.assertEqual(metrics["entries_total"], 7)
        self.assertEqual(metrics["mean_entries_per_run"], 1.75)
        self.assertEqual(metrics["min_entries_per_run"], 1)
        self.assertEqual(metrics["max_entries_per_run"], 3)
        self.assertEqual(metrics["mean_turn_stability"], 0.5)
        self.assertAlmostEqual(metrics["stable_core_rate"], 1 / 3)
        self.assertEqual(
            metrics["by_kind"]["value_changed"],
            {"entries": 6, "runs_present": 4, "run_prevalence": 1.0,
             "mean_per_run": 1.5},
        )
        self.assertEqual(metrics["by_kind"]["extra"]["entries"], 1)
        self.assertEqual(metrics["by_kind"]["extra"]["runs_present"], 1)
        self.assertEqual(metrics["by_kind"]["missing"]["entries"], 0)
        self.assertEqual(metrics["by_severity"]["high"]["entries"], 6)
        self.assertEqual(metrics["by_severity"]["medium"]["entries"], 1)
        self.assertEqual(report["extra_turns"], [{
            "turn_id": "tx", "runs_present": 1, "run_prevalence": 0.25,
            "classification": "intermittent_extra",
        }])
        signatures = {
            (row["path"], row["kind"]): row for row in report["signatures"]
        }
        t3_signature = signatures[("turns[t3].calls[confirm].args.channel",
                                   "value_changed")]
        self.assertEqual(t3_signature["classification"], "persistent")
        self.assertEqual(t3_signature["runs_present"], 4)
        self.assertEqual(t3_signature["occurrences"], 4)
        t2_signature = signatures[("turns[t2].calls[book].args.time",
                                   "value_changed")]
        self.assertEqual(t2_signature["classification"], "intermittent")
        self.assertEqual(t2_signature["run_prevalence"], 0.5)
        self.assertEqual(signatures[("turns[tx]", "extra")]["classification"],
                         "single_run")
        self.assertEqual(metrics["distinct_signatures"], 3)
        self.assertEqual(metrics["persistent_signatures"], 1)
        self.assertEqual(metrics["intermittent_signatures"], 1)
        self.assertEqual(metrics["single_run_signatures"], 1)
        self.assertEqual(report["signatures"][0]["runs_present"], 4)
        self.assertEqual(len(report["per_run"]), 4)
        self.assertEqual(len(report["reports"]), 4)
        self.assertEqual(len(report["input_hashes"]), 4)
        self.assertTrue(all(len(item) == 64 for item in report["input_hashes"]))

    def test_all_clean_runs_pass_and_are_not_flaky(self):
        report = grade_flakiness(
            self.recorded(), [self.run_trace(), self.run_trace(), self.run_trace()]
        )
        self.assertTrue(report["passed"])
        self.assertFalse(report["flaky"])
        self.assertEqual(report["stable_core"], ["t1", "t2", "t3"])
        self.assertEqual(report["flaky_turns"], [])
        self.assertEqual(report["signatures"], [])
        self.assertEqual(report["extra_turns"], [])
        metrics = report["metrics"]
        self.assertEqual(metrics["clean_rate"], 1.0)
        self.assertTrue(metrics["clean_all_observed"])
        self.assertEqual(metrics["entries_total"], 0)
        self.assertEqual(metrics["mean_turn_stability"], 1.0)
        self.assertEqual(metrics["mean_pairwise_jaccard"], 1.0)
        self.assertEqual(metrics["by_kind"]["missing"]["entries"], 0)

    def test_identical_drift_every_run_is_systematic_not_flaky(self):
        drifted = self.run_trace(t2_time="11:00")
        report = grade_flakiness(self.recorded(), [drifted, drifted, drifted])
        self.assertFalse(report["passed"])
        self.assertFalse(report["flaky"])
        self.assertEqual(report["flaky_turns"], [])
        self.assertEqual(report["persistent_drift_turns"], ["t2"])
        self.assertEqual(report["metrics"]["persistent_signatures"], 1)
        self.assertEqual(report["metrics"]["mean_pairwise_jaccard"], 1.0)
        relaxed = grade_flakiness(
            self.recorded(), [drifted, drifted], min_clean_rate=0.0
        )
        self.assertTrue(relaxed["passed"])

    def test_new_value_every_run_is_one_persistent_signature(self):
        report = grade_flakiness(self.recorded(), [
            self.run_trace(t2_time="11:00"),
            self.run_trace(t2_time="12:00"),
            self.run_trace(t2_time="13:00"),
        ])
        self.assertFalse(report["flaky"])
        self.assertEqual(len(report["signatures"]), 1)
        self.assertEqual(report["signatures"][0]["classification"], "persistent")
        self.assertEqual(report["signatures"][0]["occurrences"], 3)

    def test_clean_rate_gate_and_missing_turn_stability(self):
        recorded = trace([action("t1"), action("t2", name="confirm")])
        full = trace([action("t1"), action("t2", name="confirm")])
        dropped = trace([action("t1")])
        report = grade_flakiness(recorded, [full, full, dropped])
        self.assertFalse(report["passed"])
        self.assertTrue(report["flaky"])
        self.assertAlmostEqual(report["metrics"]["clean_rate"], 2 / 3)
        rows = {row["turn_id"]: row for row in report["turns"]}
        self.assertEqual(rows["t2"]["classification"], "flaky")
        self.assertEqual(rows["t2"]["missing_runs"], 1)
        self.assertEqual(rows["t2"]["present_runs"], 2)
        self.assertEqual(rows["t2"]["drifted_runs"], 0)
        self.assertEqual(rows["t2"]["by_kind"]["missing"], 1)
        relaxed = grade_flakiness(recorded, [full, full, dropped],
                                   min_clean_rate=0.5)
        self.assertTrue(relaxed["passed"])
        always_dropped = grade_flakiness(recorded, [dropped, dropped])
        rows = {row["turn_id"]: row for row in always_dropped["turns"]}
        self.assertEqual(rows["t2"]["classification"], "persistent_drift")
        self.assertEqual(rows["t2"]["missing_runs"], 2)

    def test_declaration_drift_is_non_turn_but_still_flaky(self):
        recorded = trace([action("t1")], forbidden=["cancel"])
        clean = trace([action("t1")], forbidden=["cancel"])
        changed = trace([action("t1")], forbidden=["cancel", "refund"])
        report = grade_flakiness(recorded, [clean, changed, clean])
        self.assertEqual(report["stable_core"], ["t1"])
        self.assertTrue(report["flaky"])
        self.assertEqual(report["metrics"]["non_turn_entries"], 1)
        self.assertEqual(report["metrics"]["non_turn_runs_present"], 1)
        self.assertEqual(report["signatures"][0]["path"], "forbidden_calls")
        self.assertEqual(report["signatures"][0]["classification"], "single_run")

    def test_extra_turn_ordering_and_determinism(self):
        recorded = trace([action("t1")])
        base = [action("t1")]
        runs = [
            trace(base + [{"id": "tb", "action": False, "calls": []},
                          {"id": "ta", "action": False, "calls": []}]),
            trace(base + [{"id": "ta", "action": False, "calls": []}]),
            trace(base + [{"id": "ta", "action": False, "calls": []}]),
        ]
        report = grade_flakiness(recorded, runs)
        self.assertEqual(
            [(row["turn_id"], row["runs_present"], row["classification"])
             for row in report["extra_turns"]],
            [("ta", 3, "persistent_extra"), ("tb", 1, "intermittent_extra")],
        )
        again = grade_flakiness(recorded, runs)
        self.assertEqual(
            json.dumps(report, sort_keys=True),
            json.dumps(again, sort_keys=True),
        )

    def test_sensitive_values_stay_masked_in_embedded_reports(self):
        recorded = trace([action("t1", args={"api_key": "recorded-secret"})])
        rotated = trace([action("t1", args={"api_key": "replayed-secret"})])
        report = grade_flakiness(recorded, [recorded, rotated])
        rendered = json.dumps(report)
        self.assertNotIn("recorded-secret", rendered)
        self.assertNotIn("replayed-secret", rendered)
        self.assertEqual(report["flaky_turns"], ["t1"])

    def test_empty_recorded_trace_has_no_turn_stability(self):
        recorded = trace([])
        report = grade_flakiness(recorded, [trace([]), trace([])])
        self.assertTrue(report["passed"])
        self.assertEqual(report["turns"], [])
        self.assertIsNone(report["metrics"]["mean_turn_stability"])
        self.assertIsNone(report["metrics"]["stable_core_rate"])

    def test_validation_requires_two_runs_and_a_rate(self):
        recorded = self.recorded()
        with self.assertRaises(TraceError):
            grade_flakiness(recorded, [])
        with self.assertRaises(TraceError):
            grade_flakiness(recorded, [self.run_trace()])
        for bad in (-0.1, 1.1, float("nan"), float("inf"), True, "1"):
            with self.assertRaises(TraceError):
                grade_flakiness(
                    recorded, [self.run_trace(), self.run_trace()],
                    min_clean_rate=bad,
                )

    def test_cli_flakiness_text_json_and_exit_codes(self):
        import contextlib
        import io

        from tracegrade.cli import main

        recorded = str(ROOT / "examples" / "replay-recorded.json")
        clean = str(ROOT / "examples" / "replay-run-clean.json")
        replayed = str(ROOT / "examples" / "replay-replayed.json")
        late = str(ROOT / "examples" / "replay-run-late.json")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["flakiness", recorded, clean, replayed, late])
        self.assertEqual(code, 1)
        text = output.getvalue()
        self.assertIn("trace replay-booking: FAIL", text)
        self.assertIn("runs 3 clean 1 drifted 2 clean rate 0.333", text)
        self.assertIn("flaky True", text)
        self.assertIn("kind missing 0 in 0/3 runs extra 1 in 1/3 runs", text)
        self.assertIn("stable core turns: t1", text)
        self.assertIn("flaky turn t2: unchanged 1/3 stability 0.333", text)
        self.assertIn(
            "signature intermittent high value_changed "
            "turns[t2].calls[book_slot].args.time: in 2/3 runs",
            text,
        )
        self.assertNotIn("recorded-example-key", text)
        self.assertNotIn("replayed-example-key", text)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["flakiness", recorded, clean, replayed, late, "--json"])
        self.assertEqual(code, 1)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["metrics"]["clean_runs"], 1)
        self.assertEqual(payload["stable_core"], ["t1"])
        self.assertEqual(payload["flaky_turns"], ["t2"])
        self.assertTrue(payload["flaky"])

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["flakiness", recorded, clean, replayed, late,
                         "--min-clean-rate", "0.3"])
        self.assertEqual(code, 0)
        self.assertIn("trace replay-booking: PASS", output.getvalue())

        with contextlib.redirect_stderr(io.StringIO()):
            code = main(["flakiness", recorded, clean])
        self.assertEqual(code, 2)


def budget_trace(usage_rows, budgets=None, trace_id="budget-task"):
    turns = []
    for index, usage in enumerate(usage_rows):
        turn = action(f"t{index + 1}", name=f"step{index + 1}")
        turn.update(usage)
        turns.append(turn)
    data = {"id": trace_id, "turns": turns}
    if budgets is not None:
        data["budgets"] = budgets
    return parse_trace(data)


BUDGETS = {
    "per_turn": {"tokens": 500, "cost_usd": 0.3, "latency_ms": 2000},
    "total": {"tokens": 1200, "cost_usd": 0.7, "latency_ms": 4500},
}
GOLDEN_USAGE = [
    {"tokens": 300, "cost_usd": 0.18, "latency_ms": 900},
    {"tokens": 400, "cost_usd": 0.24, "latency_ms": 1200},
]


class BudgetTests(unittest.TestCase):
    def test_within_budget_and_efficiency_vs_golden(self):
        golden = budget_trace(GOLDEN_USAGE, BUDGETS)
        candidate = budget_trace([
            {"tokens": 350, "cost_usd": 0.21, "latency_ms": 1000},
            {"tokens": 450, "cost_usd": 0.27, "latency_ms": 1300},
        ])
        report = grade_trace(golden, candidate)
        self.assertTrue(report.passed)
        budget = report.metrics["budget"]
        self.assertTrue(budget["declared"])
        self.assertTrue(budget["within_budget"])
        self.assertEqual(budget["over_budget_turns"], 0)
        self.assertEqual(report.over_budget_turns, [])
        dims = budget["dimensions"]
        self.assertEqual(dims["tokens"]["golden_total"], 700)
        self.assertEqual(dims["tokens"]["candidate_total"], 800)
        self.assertAlmostEqual(dims["tokens"]["efficiency"], 0.875)
        self.assertAlmostEqual(dims["cost_usd"]["efficiency"], 0.875)
        self.assertAlmostEqual(dims["latency_ms"]["efficiency"], 2100 / 2300)
        self.assertAlmostEqual(
            budget["efficiency_score"], (0.875 + 0.875 + 2100 / 2300) / 3
        )
        self.assertEqual(budget["efficiency_dimensions"],
                         ["tokens", "cost_usd", "latency_ms"])
        self.assertEqual(budget["worst_dimension"], "tokens")
        self.assertEqual(dims["tokens"]["total_headroom"], 400)
        self.assertFalse(dims["tokens"]["total_over_budget"])

    def test_over_budget_turn_fails_gate_despite_correct_calls(self):
        golden = budget_trace(GOLDEN_USAGE, BUDGETS)
        candidate = budget_trace([
            {"tokens": 350, "cost_usd": 0.21, "latency_ms": 1000},
            {"tokens": 650, "cost_usd": 0.42, "latency_ms": 2600},
        ])
        report = grade_trace(golden, candidate)
        self.assertEqual(report.metrics["action_accuracy"], 1.0)
        self.assertFalse(report.passed)
        budget = report.metrics["budget"]
        self.assertFalse(budget["within_budget"])
        self.assertEqual(budget["over_budget_turns"], 1)
        self.assertEqual(budget["over_budget_entries"], 3)
        rows = {(r["turn_id"], r["dimension"]): r
                for r in report.over_budget_turns}
        self.assertEqual(rows[("t2", "tokens")]["excess"], 150)
        self.assertAlmostEqual(rows[("t2", "tokens")]["ratio"], 1.3)
        self.assertAlmostEqual(rows[("t2", "cost_usd")]["excess"], 0.12)
        self.assertEqual(rows[("t2", "latency_ms")]["value"], 2600.0)

    def test_example_total_budgets_also_fail(self):
        golden = load_trace(ROOT / "examples" / "budget-golden.json")
        candidate = load_trace(ROOT / "examples" / "budget-candidate.json")
        report = grade_trace(golden, candidate)
        self.assertFalse(report.passed)
        budget = report.metrics["budget"]
        self.assertTrue(budget["total_over_budget"])
        dims = budget["dimensions"]
        self.assertTrue(dims["tokens"]["total_over_budget"])
        self.assertEqual(dims["tokens"]["total_excess"], 50)
        self.assertTrue(dims["cost_usd"]["total_over_budget"])
        self.assertFalse(dims["latency_ms"]["total_over_budget"])
        self.assertAlmostEqual(budget["efficiency_score"], 0.6800715563506262)
        clean = load_trace(ROOT / "examples" / "budget-candidate-clean.json")
        self.assertTrue(grade_trace(golden, clean).passed)

    def test_exact_budget_boundary_passes(self):
        budgets = {"per_turn": {"tokens": 500},
                   "total": {"tokens": 1000}}
        golden = budget_trace([{"tokens": 400}, {"tokens": 400}], budgets)
        candidate = budget_trace([{"tokens": 500}, {"tokens": 500}])
        report = grade_trace(golden, candidate)
        self.assertTrue(report.passed)
        self.assertTrue(report.metrics["budget"]["within_budget"])
        self.assertEqual(
            report.metrics["budget"]["dimensions"]["tokens"]["total_headroom"],
            0,
        )

    def test_unmeasured_budgeted_dimension_fails_gate(self):
        golden = budget_trace(GOLDEN_USAGE, BUDGETS)
        candidate = budget_trace([
            {"tokens": 350, "cost_usd": 0.21, "latency_ms": 1000},
            {},
        ])
        report = grade_trace(golden, candidate)
        self.assertFalse(report.passed)
        budget = report.metrics["budget"]
        self.assertFalse(budget["within_budget"])
        self.assertEqual(budget["unmeasured_budgeted_turns"], 3)
        self.assertIsNone(budget["efficiency_score"])
        self.assertEqual(budget["efficiency_dimensions"], [])

    def test_partial_golden_measurement_limits_efficiency_only(self):
        golden = budget_trace(
            [{"tokens": 300, "cost_usd": 0.18},
             {"tokens": 400, "cost_usd": 0.24}],
            {"total": {"tokens": 1200}},
        )
        candidate = budget_trace([
            {"tokens": 350, "cost_usd": 0.21, "latency_ms": 1000},
            {"tokens": 450, "cost_usd": 0.27, "latency_ms": 1300},
        ])
        report = grade_trace(golden, candidate)
        self.assertTrue(report.passed)
        budget = report.metrics["budget"]
        self.assertEqual(budget["efficiency_dimensions"],
                         ["tokens", "cost_usd"])
        self.assertIsNone(budget["dimensions"]["latency_ms"]["efficiency"])
        self.assertFalse(budget["dimensions"]["latency_ms"]["complete"])

    def test_no_budgets_reports_efficiency_without_gate(self):
        golden = budget_trace(GOLDEN_USAGE)
        candidate = budget_trace([
            {"tokens": 150, "cost_usd": 0.09, "latency_ms": 450},
            {"tokens": 200, "cost_usd": 0.12, "latency_ms": 600},
        ])
        report = grade_trace(golden, candidate)
        self.assertTrue(report.passed)
        budget = report.metrics["budget"]
        self.assertFalse(budget["declared"])
        self.assertIsNone(budget["within_budget"])
        self.assertIsNone(budget["total_over_budget"])
        # Half the golden usage caps at exact, ratio keeps the detail.
        self.assertEqual(budget["efficiency_score"], 1.0)
        self.assertEqual(
            budget["dimensions"]["tokens"]["golden_ratio"], 2.0
        )

    def test_candidate_budgets_never_count(self):
        golden = budget_trace(GOLDEN_USAGE)
        candidate = budget_trace(
            [{"tokens": 9000, "cost_usd": 9.0, "latency_ms": 9000},
             {"tokens": 9000, "cost_usd": 9.0, "latency_ms": 9000}],
            {"per_turn": {"tokens": 1}, "total": {"tokens": 1}},
        )
        report = grade_trace(golden, candidate)
        self.assertTrue(report.passed)
        self.assertFalse(report.metrics["budget"]["declared"])

    def test_zero_usage_and_zero_budget_edges(self):
        golden = budget_trace(
            [{"tokens": 0, "cost_usd": 0.0}],
            {"per_turn": {"cost_usd": 0.0}},
        )
        free = budget_trace([{"tokens": 0, "cost_usd": 0.0}])
        report = grade_trace(golden, free)
        self.assertTrue(report.passed)
        dims = report.metrics["budget"]["dimensions"]
        self.assertEqual(dims["tokens"]["efficiency"], 1.0)
        self.assertIsNone(dims["tokens"]["golden_ratio"])
        paid = budget_trace([{"tokens": 10, "cost_usd": 0.1}])
        report = grade_trace(golden, paid)
        self.assertFalse(report.passed)
        self.assertEqual(
            report.metrics["budget"]["dimensions"]["tokens"]["efficiency"],
            0.0,
        )
        row = report.over_budget_turns[0]
        self.assertEqual(row["dimension"], "cost_usd")
        self.assertIsNone(row["ratio"])
        self.assertAlmostEqual(row["excess"], 0.1)

    def test_validation_rejects_bad_usage_and_budgets(self):
        bad_turns = [
            [{"tokens": -1}], [{"tokens": 1.5}], [{"tokens": True}],
            [{"cost_usd": -0.1}], [{"latency_ms": float("inf")}],
            [{"cost_usd": "0.1"}],
        ]
        for rows in bad_turns:
            with self.assertRaises(TraceError):
                budget_trace(rows)
        bad_budgets = [
            {}, {"weekly": {"tokens": 1}}, {"total": {}},
            {"total": {"calls": 1}}, {"total": {"tokens": 1.5}},
            {"total": {"tokens": -1}}, {"per_turn": {"cost_usd": True}},
            [],
        ]
        for budgets in bad_budgets:
            with self.assertRaises(TraceError):
                budget_trace([{"tokens": 1}], budgets)

    def test_usage_and_budgets_bind_input_hash(self):
        plain = budget_trace([{}, {}])
        measured = budget_trace(GOLDEN_USAGE)
        budgeted = budget_trace(GOLDEN_USAGE, BUDGETS)
        candidate = budget_trace(GOLDEN_USAGE)
        self.assertNotEqual(input_hash(plain, candidate),
                            input_hash(measured, candidate))
        self.assertNotEqual(input_hash(measured, candidate),
                            input_hash(budgeted, candidate))
        self.assertEqual(input_hash(budgeted, candidate),
                         input_hash(budget_trace(GOLDEN_USAGE, BUDGETS),
                                    candidate))

    def test_replay_drift_reports_usage_at_low_severity(self):
        recorded = budget_trace(GOLDEN_USAGE)
        replayed = budget_trace([
            {"tokens": 300, "cost_usd": 0.18, "latency_ms": 950},
            {"tokens": 400, "cost_usd": 0.24},
        ])
        report = replay_drift(recorded, replayed)
        entries = {(e["path"], e["kind"]): e for e in report["entries"]}
        changed = entries[("turns[t1].latency_ms", "value_changed")]
        self.assertEqual(changed["severity"], "low")
        self.assertEqual(changed["recorded"], 900.0)
        self.assertIn(("turns[t2].latency_ms", "missing"), entries)

    def test_cli_budget_text_json_and_exit_codes(self):
        import contextlib
        import io

        from tracegrade.cli import main

        golden = str(ROOT / "examples" / "budget-golden.json")
        over = str(ROOT / "examples" / "budget-candidate.json")
        clean = str(ROOT / "examples" / "budget-candidate-clean.json")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["grade", golden, over])
        self.assertEqual(code, 1)
        text = output.getvalue()
        self.assertIn("budget within False over turns 1 entries 3", text)
        self.assertIn("efficiency 0.680 worst latency_ms", text)
        self.assertIn("budget tokens candidate 1250 golden 900", text)
        self.assertIn("over budget c2 cost_usd 0.42 over 0.3 excess 0.12",
                      text)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["grade", golden, clean, "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(output.getvalue())
        self.assertTrue(payload["metrics"]["budget"]["within_budget"])
        self.assertEqual(payload["over_budget_turns"], [])



if __name__ == "__main__":
    unittest.main()
