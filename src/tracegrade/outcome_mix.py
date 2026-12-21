"""Outcome mix report over trace terminal states.

Pass rate compresses every ending into two buckets. Outcome mix
keeps the endings apart: completed, failed, timed out, truncated,
and abandoned traces fail for different reasons and need different
fixes. This report folds terminal states into counts, shares, and
the non completion rate.

States are read as recorded, normalized for case and separators.
Unknown states are named, not folded into failure.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

KNOWN = frozenset({
    "completed", "passed", "failed", "timeout", "timed_out",
    "truncated", "abandoned", "error", "cancelled",
})
COMPLETED = frozenset({"completed", "passed"})


@dataclass(frozen=True)
class OutcomeMixReport:
    """Terminal state shape across traces."""

    traces: int
    by_outcome: dict[str, int] = field(default_factory=dict)
    unknown_outcomes: tuple[str, ...] = ()

    @property
    def completion_rate(self) -> float | None:
        if not self.traces:
            return None
        done = sum(self.by_outcome.get(name, 0) for name in COMPLETED)
        return done / self.traces

    @property
    def dominant_failure(self) -> str | None:
        failures = {
            name: count for name, count in self.by_outcome.items()
            if name not in COMPLETED
        }
        if not failures:
            return None
        return max(failures, key=lambda name: (failures[name], name))

    def to_dict(self) -> dict:
        return {
            "traces": self.traces,
            "by_outcome": self.by_outcome,
            "completion_rate": self.completion_rate,
            "dominant_failure": self.dominant_failure,
            "unknown_outcomes": list(self.unknown_outcomes),
        }

    def to_markdown(self) -> str:
        rate = self.completion_rate
        rate_text = "n/a" if rate is None else f"{rate:.1%}"
        return (
            "## Outcome mix\n\n"
            f"Traces: {self.traces}. Completion: {rate_text}. "
            f"Dominant failure: {self.dominant_failure}.\n"
        )


def outcome_mix_report(
    traces: Iterable[Mapping[str, Any]],
) -> OutcomeMixReport:
    """Fold trace terminal states into outcome measures."""
    by_outcome: dict[str, int] = {}
    unknown: set[str] = set()
    total = 0
    for trace in traces:
        if not isinstance(trace, Mapping):
            raise ValueError("traces must be mappings")
        total += 1
        state = trace.get("outcome", trace.get("state", trace.get("status")))
        label = ""
        if isinstance(state, str) and state.strip():
            label = re.sub(r"[^a-z]+", "_", state.strip().lower()).strip("_")
        if not label:
            label = "unknown"
        by_outcome[label] = by_outcome.get(label, 0) + 1
        if label not in KNOWN:
            unknown.add(label)
    return OutcomeMixReport(
        traces=total,
        by_outcome=dict(sorted(by_outcome.items())),
        unknown_outcomes=tuple(sorted(unknown)),
    )
