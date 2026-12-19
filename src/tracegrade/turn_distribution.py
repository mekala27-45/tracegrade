"""Turn distribution report over trace lengths.

Mean turns hides the tail. A cohort where most traces finish in
four turns and a tenth run past forty has a looping minority that
the mean averages away. This report folds trace turn counts into
percentiles, the share past a turn budget, and the longest traces
by identifier.

Turns are counted as recorded. A trace truncated by a harness limit
reads as exactly the budget, which the past budget share surfaces.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TurnDistributionReport:
    """Trace length shape against a turn budget."""

    traces: int
    median_turns: float | None
    p90_turns: float | None
    past_budget: tuple[str, ...] = ()
    longest: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    budget: int = 25

    @property
    def past_budget_share(self) -> float | None:
        if not self.traces:
            return None
        return len(self.past_budget) / self.traces

    def to_dict(self) -> dict:
        return {
            "traces": self.traces,
            "median_turns": self.median_turns,
            "p90_turns": self.p90_turns,
            "budget": self.budget,
            "past_budget": list(self.past_budget),
            "past_budget_share": self.past_budget_share,
            "longest": [list(pair) for pair in self.longest],
        }

    def to_markdown(self) -> str:
        return (
            "## Turn distribution\n\n"
            f"Traces: {self.traces}. Median turns: {self.median_turns}. "
            f"Past budget {self.budget}: {len(self.past_budget)}.\n"
        )


def turn_distribution_report(
    traces: Iterable[Mapping[str, Any]],
    *,
    budget: int = 25,
    longest_limit: int = 5,
) -> TurnDistributionReport:
    """Fold trace turn counts into distribution measures."""
    if budget < 1:
        raise ValueError("budget must be at least 1")
    lengths: list[tuple[str, int]] = []
    for trace in traces:
        if not isinstance(trace, Mapping):
            raise ValueError("traces must be mappings")
        turns = trace.get("turns", trace.get("calls"))
        if isinstance(turns, list):
            count = len(turns)
        elif isinstance(turns, int) and not isinstance(turns, bool) and turns >= 0:
            count = turns
        else:
            raise ValueError("traces need a turns list or count")
        identifier = trace.get("id", trace.get("trace_id"))
        lengths.append((
            str(identifier) if identifier is not None else "unknown", count
        ))
    counts = sorted(count for _, count in lengths)
    p90 = None
    if counts:
        index = min(int(0.9 * len(counts)), len(counts) - 1)
        p90 = float(counts[index])
    ordered = sorted(lengths, key=lambda pair: -pair[1])
    return TurnDistributionReport(
        traces=len(lengths),
        median_turns=statistics.median(counts) if counts else None,
        p90_turns=p90,
        past_budget=tuple(sorted(name for name, count in lengths if count > budget)),
        longest=tuple(ordered[:longest_limit]),
        budget=budget,
    )
