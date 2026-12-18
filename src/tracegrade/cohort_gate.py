"""Cohort regression gate over two sets of grade reports.

Grading one trace answers whether that run was right. Shipping a
change needs the cohort answer: did the pass rate hold, which cases
flipped from pass to fail, and which metric moved most. This gate
compares a baseline cohort of grade report dicts against a candidate
cohort, matched by case id. Cases present on only one side are named
instead of dropped, because a silently shrinking cohort is how a pass
rate improves without anything getting better.

The gate fails when the candidate pass rate drops by more than the
allowed tolerance, when any case flips pass to fail beyond the flip
budget, or when a watched metric mean drops past its tolerance. Every
failure names its evidence so the verdict can be argued with.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MetricDelta:
    """Mean movement of one numeric metric across matched cases."""

    metric: str
    baseline_mean: float | None
    candidate_mean: float | None
    cases: int

    @property
    def delta(self) -> float | None:
        if self.baseline_mean is None or self.candidate_mean is None:
            return None
        return self.candidate_mean - self.baseline_mean

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "baseline_mean": self.baseline_mean,
            "candidate_mean": self.candidate_mean,
            "delta": self.delta,
            "cases": self.cases,
        }


@dataclass(frozen=True)
class CohortGateReport:
    """Pass rate, flips, and metric movement between two cohorts."""

    matched: int
    baseline_pass_rate: float | None
    candidate_pass_rate: float | None
    flips_to_fail: tuple[str, ...]
    flips_to_pass: tuple[str, ...]
    only_baseline: tuple[str, ...]
    only_candidate: tuple[str, ...]
    metric_deltas: tuple[MetricDelta, ...]
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.failures

    @property
    def pass_rate_delta(self) -> float | None:
        if self.baseline_pass_rate is None or self.candidate_pass_rate is None:
            return None
        return self.candidate_pass_rate - self.baseline_pass_rate

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "matched": self.matched,
            "baseline_pass_rate": self.baseline_pass_rate,
            "candidate_pass_rate": self.candidate_pass_rate,
            "pass_rate_delta": self.pass_rate_delta,
            "flips_to_fail": list(self.flips_to_fail),
            "flips_to_pass": list(self.flips_to_pass),
            "only_baseline": list(self.only_baseline),
            "only_candidate": list(self.only_candidate),
            "metric_deltas": [delta.to_dict() for delta in self.metric_deltas],
            "failures": list(self.failures),
        }

    def to_markdown(self) -> str:
        verdict = "pass" if self.passed else "fail"
        lines = [
            "## Cohort regression gate",
            "",
            f"Verdict: {verdict}. Matched cases: {self.matched}. "
            f"Flips to fail: {len(self.flips_to_fail)}. "
            f"Flips to pass: {len(self.flips_to_pass)}.",
        ]
        for failure in self.failures:
            lines.append(f"- {failure}")
        return "\n".join(lines) + "\n"


def _index(reports: Iterable[Mapping[str, Any]], label: str) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for report in reports:
        if not isinstance(report, Mapping):
            raise ValueError(f"{label} reports must be mappings")
        case_id = report.get("id", report.get("case_id"))
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{label} reports need a case id")
        if case_id in indexed:
            raise ValueError(f"duplicate {label} case id: {case_id}")
        if not isinstance(report.get("passed"), bool):
            raise ValueError(f"{label} report {case_id} needs a boolean passed")
        indexed[case_id] = report
    return indexed


def _metric_value(report: Mapping[str, Any], metric: str) -> float | None:
    value = report.get(metric)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def cohort_regression_gate(
    baseline: Iterable[Mapping[str, Any]],
    candidate: Iterable[Mapping[str, Any]],
    *,
    metrics: Iterable[str] = (),
    max_pass_rate_drop: float = 0.0,
    max_flips_to_fail: int = 0,
    metric_tolerances: Mapping[str, float] | None = None,
) -> CohortGateReport:
    """Gate a candidate cohort against a baseline cohort by case id."""
    if max_pass_rate_drop < 0 or max_flips_to_fail < 0:
        raise ValueError("tolerances must not be negative")
    tolerances = dict(metric_tolerances or {})
    watched = tuple(dict.fromkeys([*metrics, *tolerances]))
    base = _index(baseline, "baseline")
    cand = _index(candidate, "candidate")
    matched_ids = sorted(base.keys() & cand.keys())

    def pass_rate(indexed: dict[str, Mapping[str, Any]], ids: list[str]) -> float | None:
        if not ids:
            return None
        return sum(1 for case_id in ids if indexed[case_id]["passed"]) / len(ids)

    baseline_rate = pass_rate(base, matched_ids)
    candidate_rate = pass_rate(cand, matched_ids)
    flips_to_fail = tuple(
        case_id for case_id in matched_ids
        if base[case_id]["passed"] and not cand[case_id]["passed"]
    )
    flips_to_pass = tuple(
        case_id for case_id in matched_ids
        if not base[case_id]["passed"] and cand[case_id]["passed"]
    )

    deltas: list[MetricDelta] = []
    for metric in watched:
        pairs = [
            (_metric_value(base[case_id], metric), _metric_value(cand[case_id], metric))
            for case_id in matched_ids
        ]
        usable = [(b, c) for b, c in pairs if b is not None and c is not None]
        if usable:
            deltas.append(MetricDelta(
                metric,
                sum(b for b, _ in usable) / len(usable),
                sum(c for _, c in usable) / len(usable),
                len(usable),
            ))
        else:
            deltas.append(MetricDelta(metric, None, None, 0))

    failures: list[str] = []
    if not matched_ids:
        failures.append("no matched cases between cohorts")
    if baseline_rate is not None and candidate_rate is not None:
        drop = baseline_rate - candidate_rate
        if drop > max_pass_rate_drop:
            failures.append(
                f"pass rate dropped {drop:.3f}, more than allowed {max_pass_rate_drop:.3f}"
            )
    if len(flips_to_fail) > max_flips_to_fail:
        failures.append(
            f"{len(flips_to_fail)} cases flipped pass to fail: "
            + ", ".join(flips_to_fail)
        )
    for delta in deltas:
        tolerance = tolerances.get(delta.metric)
        if tolerance is not None and delta.delta is not None and delta.delta < -tolerance:
            failures.append(
                f"metric {delta.metric} mean dropped {-delta.delta:.3f}, "
                f"more than allowed {tolerance:.3f}"
            )

    return CohortGateReport(
        matched=len(matched_ids),
        baseline_pass_rate=baseline_rate,
        candidate_pass_rate=candidate_rate,
        flips_to_fail=flips_to_fail,
        flips_to_pass=flips_to_pass,
        only_baseline=tuple(sorted(base.keys() - cand.keys())),
        only_candidate=tuple(sorted(cand.keys() - base.keys())),
        metric_deltas=tuple(deltas),
        failures=tuple(failures),
    )
