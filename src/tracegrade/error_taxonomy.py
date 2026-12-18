"""Error taxonomy report over grade report failure reasons.

Pass rate says how often traces fail. Taxonomy says how. This report
folds failure reasons across grade reports into a ranked taxonomy
with case counts, share of failing cases, and cooccurrence between
reasons, so fixing the top reason is argued from evidence instead of
the most recent failure someone read.

Reasons are read from the shapes grade reports already emit: a
reasons list, a failures list of reason strings or mappings, or a
single reason field. Passing cases contribute no reasons.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any


@dataclass(frozen=True)
class ErrorTaxonomyReport:
    """Ranked failure reasons over a cohort of grade reports."""

    cases: int
    failing_cases: int
    reason_counts: dict[str, int] = field(default_factory=dict)
    cooccurrence: dict[str, int] = field(default_factory=dict)

    @property
    def top_reason(self) -> str | None:
        if not self.reason_counts:
            return None
        return max(self.reason_counts, key=lambda r: (self.reason_counts[r], r))

    def share(self, reason: str) -> float | None:
        if not self.failing_cases:
            return None
        return self.reason_counts.get(reason, 0) / self.failing_cases

    def to_dict(self) -> dict:
        return {
            "cases": self.cases,
            "failing_cases": self.failing_cases,
            "reason_counts": self.reason_counts,
            "cooccurrence": self.cooccurrence,
            "top_reason": self.top_reason,
        }

    def to_markdown(self) -> str:
        lines = [
            "## Error taxonomy",
            "",
            f"Cases: {self.cases}. Failing: {self.failing_cases}. "
            f"Top reason: {self.top_reason}.",
            "",
        ]
        for reason, count in sorted(self.reason_counts.items(), key=lambda kv: -kv[1]):
            lines.append(f"- {reason}: {count}")
        return "\n".join(lines) + "\n"


def _reasons(report: Mapping[str, Any]) -> list[str]:
    found: list[str] = []
    raw = report.get("reasons")
    if isinstance(raw, list):
        found.extend(str(item) for item in raw if isinstance(item, str))
    failures = report.get("failures")
    if isinstance(failures, list):
        for failure in failures:
            if isinstance(failure, str):
                found.append(failure)
            elif isinstance(failure, Mapping) and isinstance(failure.get("reason"), str):
                found.append(failure["reason"])
    single = report.get("reason")
    if isinstance(single, str):
        found.append(single)
    return sorted(set(found))


def error_taxonomy_report(
    reports: Iterable[Mapping[str, Any]],
) -> ErrorTaxonomyReport:
    """Fold failure reasons across grade reports into a taxonomy."""
    reason_counts: dict[str, int] = {}
    cooccurrence: dict[str, int] = {}
    cases = 0
    failing = 0
    for report in reports:
        if not isinstance(report, Mapping):
            raise ValueError("grade reports must be mappings")
        cases += 1
        reasons = _reasons(report)
        if report.get("passed") is True and not reasons:
            continue
        if reasons:
            failing += 1
        elif report.get("passed") is False:
            failing += 1
            reasons = ["unspecified"]
        for reason in reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        for left, right in combinations(reasons, 2):
            key = f"{left} + {right}"
            cooccurrence[key] = cooccurrence.get(key, 0) + 1
    return ErrorTaxonomyReport(
        cases=cases,
        failing_cases=failing,
        reason_counts=dict(sorted(reason_counts.items())),
        cooccurrence=dict(sorted(cooccurrence.items())),
    )
