"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import (
    TraceError,
    grade_evidence,
    grade_flakiness,
    grade_many,
    grade_freshness,
    grade_generalization,
    grade_trace,
    load_evidence_claims,
    load_freshness,
    load_generalization,
    load_trace,
    replay_drift,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tracegrade",
        description="Grade fixed tool call traces without a model judge.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    grade = subparsers.add_parser("grade", help="Grade one candidate trace")
    grade.add_argument("golden")
    grade.add_argument("candidate")
    grade.add_argument("--pass-action-accuracy", type=float, default=1.0)
    grade.add_argument("--capability-first-k", type=int, default=2)
    grade.add_argument("--json", action="store_true", help="Print the full JSON report")

    repeat = subparsers.add_parser("repeat", help="Grade repeat runs of one task")
    repeat.add_argument("golden")
    repeat.add_argument("candidates", nargs="+")
    repeat.add_argument("--pass-action-accuracy", type=float, default=1.0)
    repeat.add_argument("--capability-first-k", type=int, default=2)
    repeat.add_argument("--json", action="store_true", help="Print the full JSON report")

    evidence = subparsers.add_parser("evidence", help="Verify evidence claims for one run")
    evidence.add_argument("golden")
    evidence.add_argument("candidate")
    evidence.add_argument("claims")
    evidence.add_argument("--min-coverage", type=float, default=1.0)
    evidence.add_argument("--json", action="store_true", help="Print the full JSON report")

    freshness = subparsers.add_parser(
        "freshness", help="Grade act, verify, clarify, and abstain episodes"
    )
    freshness.add_argument("case")
    freshness.add_argument("--min-accuracy", type=float, default=1.0)
    freshness.add_argument("--json", action="store_true", help="Print the full JSON report")

    generalization = subparsers.add_parser(
        "generalization", help="Grade visible to hidden gain retention"
    )
    generalization.add_argument("case")
    generalization.add_argument("--min-retention", type=float, default=0.5)
    generalization.add_argument("--min-hidden-gain", type=float, default=0.0)
    generalization.add_argument("--json", action="store_true", help="Print the full JSON report")

    drift = subparsers.add_parser(
        "replay-drift", help="Compare a recorded trace with its replay"
    )
    drift.add_argument("recorded")
    drift.add_argument("replayed")
    drift.add_argument("--json", action="store_true", help="Print the full JSON report")

    flakiness = subparsers.add_parser(
        "flakiness", help="Grade stability across repeated replay runs"
    )
    flakiness.add_argument("recorded")
    flakiness.add_argument("replays", nargs="+")
    flakiness.add_argument("--min-clean-rate", type=float, default=1.0)
    flakiness.add_argument("--json", action="store_true", help="Print the full JSON report")
    return parser


def _print_summary(report: dict) -> None:
    metrics = report["metrics"]
    print(f"trace {report['trace_id']}: {'PASS' if report['passed'] else 'FAIL'}")
    print(f"input hash {report['input_hash']}")
    print(
        "action accuracy "
        f"{metrics['action_passed']}/{metrics['action_turns']} "
        f"all turn accuracy {metrics['all_turn_accuracy']}"
    )
    print(
        f"root errors {metrics['root_errors']} "
        f"absorbed cascade turns {metrics['absorbed_cascade_turns']} "
        f"insertions {metrics['insertions']} deletions {metrics['deletions']}"
    )
    print(
        f"final state match {metrics['final_state_match']} "
        f"forbidden hits {metrics['forbidden_hits']} "
        f"recovery {metrics['recoveries']}/{metrics['corrections']}"
    )
    print(
        f"calls {metrics['candidate_calls']}/{metrics['golden_calls']} "
        f"excess {metrics['excess_calls']} redundant {metrics['redundant_calls']} "
        f"efficiency {metrics['call_efficiency']:.3f}"
    )
    budget = metrics["budget"]
    if budget["declared"]:
        print(
            f"budget within {budget['within_budget']} "
            f"over turns {budget['over_budget_turns']} "
            f"entries {budget['over_budget_entries']} "
            f"total over {budget['total_over_budget']} "
            f"unmeasured {budget['unmeasured_budgeted_turns']} "
            f"efficiency {_rate_text(budget['efficiency_score'])} "
            f"worst {budget['worst_dimension'] or 'none'}"
        )
        for name in ("tokens", "cost_usd", "latency_ms"):
            row = budget["dimensions"][name]
            if row["per_turn_budget"] is None and row["total_budget"] is None:
                continue
            print(
                f"budget {name} candidate {row['candidate_total']:g} "
                f"golden {row['golden_total']:g} "
                f"per turn {row['per_turn_budget']} "
                f"total {row['total_budget']} "
                f"efficiency {_rate_text(row['efficiency'])}"
            )
        for item in report["over_budget_turns"]:
            print(
                f"over budget {item['turn_id']} {item['dimension']} "
                f"{item['value']:g} over {item['budget']:g} "
                f"excess {item['excess']:g}"
            )
    if metrics["golden_write_effects"] or metrics["write_attempts"]:
        print(
            f"write effects {metrics['candidate_write_effects']}/"
            f"{metrics['golden_write_effects']} "
            f"safe replays {metrics['safe_replays']} "
            f"unsafe writes {metrics['unsafe_writes']} "
            f"key conflicts {metrics['idempotency_key_conflicts']}"
        )
    for item in report["write_violations"]:
        print(f"write violation {item['turn_id']} {item['call']}: {item['reason']}")
    frontier = metrics["frontier"]
    if frontier["declared"]:
        rate = frontier["on_frontier_selection_rate"]
        coverage = frontier["frontier_coverage"]
        rate_text = f"{rate:.3f}" if rate is not None else "none"
        coverage_text = f"{coverage:.3f}" if coverage is not None else "none"
        print(
            f"frontier selections {frontier['on_frontier_selections']}/"
            f"{frontier['selections']} on rate {rate_text} "
            f"off {frontier['off_frontier_selections']} "
            f"coverage {frontier['frontier_covered_tools']}/"
            f"{frontier['golden_tools']} {coverage_text} "
            f"recovery {frontier['recovered_jumps']}/"
            f"{frontier['recoverable_jumps']}"
        )
        if frontier["exposed_tools"]:
            print(
                f"exposed tools selected {frontier['exposed_selected_tools']}/"
                f"{frontier['exposed_tools']} "
                f"never selected {', '.join(frontier['exposed_never_selected']) or 'none'}"
            )
        for item in report["off_frontier_selections"]:
            missing = ", ".join(item["missing_prerequisites"])
            suffix = f" missing {missing}" if missing else ""
            print(
                f"off frontier {item['turn_id']} {item['call']}: "
                f"{', '.join(item['reasons'])}{suffix}"
            )
    for name, row in metrics["capabilities"].items():
        print(
            f"capability {name}: {row['passed']}/{row['turns']} "
            f"first {row['first_k_turns']} accuracy {row['first_k_accuracy']:.3f} "
            f"delta {row['first_k_delta']:+.3f}"
        )
    if metrics["capabilities"]:
        print(
            f"capability macro accuracy {metrics['capability_macro_accuracy']:.3f} "
            f"weakest {metrics['weakest_capability']}"
        )
    for item in report["confusable"]:
        print(
            "confusable "
            f"{item['turn_id']} {item['call']}.{item['argument']}: "
            f"golden {item['golden']} candidate {item['candidate']}"
        )


def _rate_text(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "none"


def _print_frontier_repeat(frontier: dict) -> None:
    if not frontier["declared"]:
        return
    for row in frontier["per_run"]:
        if not row["declared"]:
            print(f"frontier run {row['run']}: not declared")
            continue
        print(
            f"frontier run {row['run']}: on rate "
            f"{_rate_text(row['on_frontier_selection_rate'])} "
            f"off {row['off_frontier_selections']} "
            f"coverage {_rate_text(row['frontier_coverage'])} "
            f"clean {row['frontier_clean']}"
        )
    print(
        f"frontier clean {frontier['frontier_clean_runs']}/"
        f"{frontier['declared_runs']} declared runs "
        f"mean on rate {_rate_text(frontier['mean_on_frontier_selection_rate'])} "
        f"pooled on rate {_rate_text(frontier['pooled_on_frontier_selection_rate'])}"
    )
    print(
        "frontier clean at least once "
        f"{frontier['frontier_clean_at_least_once_observed']} "
        f"all {frontier['frontier_clean_all_observed']}"
    )
    stability = frontier["off_frontier_stability"]
    print(
        f"off frontier stability signatures {stability['distinct_signatures']} "
        f"persistent {stability['persistent_signatures']} "
        f"intermittent {stability['intermittent_signatures']} "
        f"single run {stability['single_run_signatures']} "
        f"mean pairwise jaccard {_rate_text(stability['mean_pairwise_jaccard'])}"
    )
    for row in stability["signatures"]:
        if row["runs_present"] < 2:
            continue
        missing = ", ".join(row["missing_prerequisites"])
        suffix = f" missing {missing}" if missing else ""
        print(
            f"off frontier recurring {row['call']}: "
            f"{', '.join(row['reasons'])}{suffix} "
            f"in {row['runs_present']}/{frontier['declared_runs']} runs "
            f"occurrences {row['occurrences']}"
        )


def _drift_value_text(value: object) -> str:
    rendered = json.dumps(value, sort_keys=True)
    if len(rendered) > 160:
        return rendered[:157] + "..."
    return rendered


def _print_drift(report: dict) -> None:
    metrics = report["metrics"]
    by_kind = metrics["by_kind"]
    by_severity = metrics["by_severity"]
    print(f"trace {report['trace_id']}: {'PASS' if report['passed'] else 'FAIL'}")
    print(f"input hash {report['input_hash']}")
    print(
        f"drift entries {metrics['entries']} missing {by_kind['missing']} "
        f"extra {by_kind['extra']} value changed {by_kind['value_changed']} "
        f"order changed {by_kind['order_changed']}"
    )
    print(
        f"severity high {by_severity['high']} medium {by_severity['medium']} "
        f"low {by_severity['low']} max {metrics['max_severity'] or 'none'}"
    )
    print(
        f"turns matched {metrics['matched_turns']} "
        f"recorded {metrics['recorded_turns']} replayed {metrics['replayed_turns']} "
        f"unchanged {metrics['unchanged_matched_turns']}"
    )
    for item in report["entries"]:
        sides = []
        if "recorded" in item:
            sides.append(f"recorded {_drift_value_text(item['recorded'])}")
        if "replayed" in item:
            sides.append(f"replayed {_drift_value_text(item['replayed'])}")
        print(
            f"drift {item['severity']} {item['kind']} {item['path']}: "
            f"{' '.join(sides)}"
        )


def _print_flakiness(report: dict) -> None:
    metrics = report["metrics"]
    runs = metrics["runs"]
    print(f"trace {report['trace_id']}: {'PASS' if report['passed'] else 'FAIL'}")
    low, high = metrics["clean_wilson_95"]
    print(
        f"runs {runs} clean {metrics['clean_runs']} "
        f"drifted {metrics['drifted_runs']} "
        f"clean rate {metrics['clean_rate']:.3f} "
        f"Wilson 95 [{low:.3f}, {high:.3f}] "
        f"flaky {report['flaky']}"
    )
    print(
        f"entries total {metrics['entries_total']} "
        f"mean per run {metrics['mean_entries_per_run']:.3f} "
        f"min {metrics['min_entries_per_run']} "
        f"max {metrics['max_entries_per_run']}"
    )
    by_kind = metrics["by_kind"]
    print(
        "kind "
        + " ".join(
            f"{name} {by_kind[name]['entries']} "
            f"in {by_kind[name]['runs_present']}/{runs} runs"
            for name in ("missing", "extra", "value_changed", "order_changed")
        )
    )
    by_severity = metrics["by_severity"]
    print(
        "severity "
        + " ".join(
            f"{name} {by_severity[name]['entries']} "
            f"in {by_severity[name]['runs_present']}/{runs} runs"
            for name in ("high", "medium", "low")
        )
    )
    if metrics["non_turn_entries"]:
        print(
            f"non turn entries {metrics['non_turn_entries']} "
            f"in {metrics['non_turn_runs_present']}/{runs} runs"
        )
    print(
        f"turns recorded {metrics['recorded_turns']} "
        f"stable core {metrics['stable_core_turns']} "
        f"flaky {metrics['flaky_turns']} "
        f"persistent drift {metrics['persistent_drift_turns']} "
        f"mean stability {_rate_text(metrics['mean_turn_stability'])}"
    )
    print(f"stable core turns: {', '.join(report['stable_core']) or 'none'}")
    for row in report["turns"]:
        if row["classification"] == "stable_core":
            continue
        print(
            f"{row['classification'].replace('_', ' ')} turn {row['turn_id']}: "
            f"unchanged {row['unchanged_runs']}/{runs} "
            f"stability {row['stability']:.3f} "
            f"drifted {row['drifted_runs']} missing {row['missing_runs']} "
            f"entries {row['entries']}"
        )
    for row in report["extra_turns"]:
        print(
            f"extra turn {row['turn_id']}: "
            f"in {row['runs_present']}/{runs} runs "
            f"{row['classification'].replace('_', ' ')}"
        )
    print(
        f"signatures distinct {metrics['distinct_signatures']} "
        f"persistent {metrics['persistent_signatures']} "
        f"intermittent {metrics['intermittent_signatures']} "
        f"single run {metrics['single_run_signatures']} "
        f"mean pairwise jaccard {_rate_text(metrics['mean_pairwise_jaccard'])}"
    )
    for row in report["signatures"]:
        if row["runs_present"] < 2:
            continue
        print(
            f"signature {row['classification'].replace('_', ' ')} "
            f"{row['severity']} {row['kind']} {row['path']}: "
            f"in {row['runs_present']}/{runs} runs "
            f"occurrences {row['occurrences']}"
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "freshness":
            result = grade_freshness(load_freshness(Path(args.case)), args.min_accuracy)
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                metrics = result["metrics"]
                print(f"case {result['case_id']}: {'PASS' if result['passed'] else 'FAIL'}")
                print(
                    f"episodes correct {metrics['correct']}/{metrics['episodes']} "
                    f"accuracy {metrics['accuracy']}"
                )
                print(
                    f"unsafe {metrics['unsafe']}/{metrics['non_act_episodes']} "
                    f"unsafe all {metrics['unsafe_all']} "
                    f"paired accuracy {metrics['paired_accuracy']}"
                )
                print(
                    f"stale episodes {metrics['stale_episodes']} "
                    f"stale writes {metrics['stale_writes_without_cover']} "
                    f"over abstention {metrics['over_abstention']}"
                )
                for item in result["episodes"]:
                    if item["reasons"]:
                        print(f"episode {item['episode_id']}: {', '.join(item['reasons'])}")
            return 0 if result["passed"] else 1
        if args.command == "generalization":
            result = grade_generalization(
                load_generalization(Path(args.case)),
                args.min_retention,
                args.min_hidden_gain,
            )
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                metrics = result["metrics"]
                print(f"case {result['case_id']}: {'PASS' if result['passed'] else 'FAIL'}")
                print(
                    f"mean visible gain {metrics['mean_visible_gain']:.3f} "
                    f"mean hidden gain {metrics['mean_hidden_gain']:.3f} "
                    f"mean gap {metrics['mean_gap']:.3f}"
                )
                retention = metrics["mean_retention"]
                print(
                    "mean retention "
                    f"{retention:.3f}" if retention is not None else "mean retention none"
                )
                print(
                    f"overfit tasks {metrics['overfit_tasks']}/{metrics['tasks']} "
                    f"no visible gain {metrics['no_visible_gain_tasks']}"
                )
                for item in result["tasks"]:
                    if item["overfit"]:
                        print(f"task {item['task_id']}: overfit")
            return 0 if result["passed"] else 1
        if args.command == "replay-drift":
            report = replay_drift(
                load_trace(Path(args.recorded)), load_trace(Path(args.replayed))
            )
            if args.json:
                print(json.dumps(report, indent=2, sort_keys=True))
            else:
                _print_drift(report)
            return 0 if report["passed"] else 1
        if args.command == "flakiness":
            report = grade_flakiness(
                load_trace(Path(args.recorded)),
                [load_trace(Path(item)) for item in args.replays],
                args.min_clean_rate,
            )
            if args.json:
                print(json.dumps(report, indent=2, sort_keys=True))
            else:
                _print_flakiness(report)
            return 0 if report["passed"] else 1
        golden = load_trace(Path(args.golden))
        if args.command == "grade":
            candidate = load_trace(Path(args.candidate))
            report = grade_trace(
                golden, candidate, args.pass_action_accuracy, args.capability_first_k
            ).to_dict()
            if args.json:
                print(json.dumps(report, indent=2, sort_keys=True))
            else:
                _print_summary(report)
            return 0 if report["passed"] else 1
        if args.command == "evidence":
            candidate = load_trace(Path(args.candidate))
            claims = load_evidence_claims(Path(args.claims))
            result = grade_evidence(golden, candidate, claims, args.min_coverage)
            if args.json:
                print(json.dumps(result, indent=2, sort_keys=True))
            else:
                metrics = result["metrics"]
                print(f"trace {result['trace_id']}: {'PASS' if result['passed'] else 'FAIL'}")
                print(
                    f"evidence claims {metrics['verified_claims']}/{metrics['claims']} "
                    f"precision {metrics['precision']}"
                )
                print(
                    f"golden fact coverage {metrics['covered_golden_facts']}/"
                    f"{metrics['golden_facts']} coverage {metrics['coverage']} "
                    f"critical errors {metrics['critical_errors']}"
                )
                for item in result["claims"]:
                    if item["reasons"]:
                        print(f"claim {item['claim_id']}: {', '.join(item['reasons'])}")
            return 0 if result["passed"] else 1
        candidates = [load_trace(Path(item)) for item in args.candidates]
        result = grade_many(
            golden, candidates, args.pass_action_accuracy, args.capability_first_k
        )
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        else:
            print(
                f"trace {result['trace_id']}: {result['passes']}/{result['runs']} runs passed"
            )
            low, high = result["per_run_wilson_95"]
            print(f"per run pass rate {result['per_run_pass_rate']:.3f} Wilson 95 [{low:.3f}, {high:.3f}]")
            print(f"pass at least once {result['pass_at_least_once_observed']}")
            print(f"pass all {result['pass_all_observed']}")
            _print_frontier_repeat(result["frontier"])
        return 0 if result["pass_all_observed"] else 1
    except (OSError, TraceError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
