"""Flaky case report over repeated grade outcomes.

A case that passes on one run and fails on the next with the same
trace is grader noise or environment drift, and it poisons every
regression gate built on top. This report folds repeated outcomes
per case into pass rates, names flaky cases between the stable
bands, and separates always failing cases, which are real signal.

Outcomes are pass booleans as recorded. A case run once cannot be
flaky here, only unknown.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FlakyCaseReport:
    """Outcome stability shape across repeated cases."""

    cases: int
    runs: int
    flaky: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    always_failing: tuple[str, ...] = ()
    always_passing: int = 0
    single_run: int = 0

    @property
    def flaky_share(self) -> float | None:
        repeated = self.cases - self.single_run
        if not repeated:
            return None
        return len(self.flaky) / repeated

    def to_dict(self) -> dict:
        return {
            "cases": self.cases,
            "runs": self.runs,
            "flaky": [list(pair) for pair in self.flaky],
            "flaky_share": self.flaky_share,
            "always_failing": list(self.always_failing),
            "always_passing": self.always_passing,
            "single_run": self.single_run,
        }

    def to_markdown(self) -> str:
        return (
            "## Flaky cases\n\n"
            f"Cases: {self.cases}. Runs: {self.runs}. "
            f"Flaky: {len(self.flaky)}. Always failing: "
            f"{len(self.always_failing)}.\n"
        )


def flaky_case_report(
    outcomes: Iterable[Mapping[str, Any]],
) -> FlakyCaseReport:
    """Fold repeated pass outcomes per case into stability bands."""
    by_case: dict[str, list[bool]] = {}
    runs = 0
    for outcome in outcomes:
        if not isinstance(outcome, Mapping):
            raise ValueError("outcomes must be mappings")
        case = outcome.get("case", outcome.get("case_id", outcome.get("id")))
        if not isinstance(case, str) or not case.strip():
            raise ValueError("outcomes need a case")
        passed = outcome.get("passed")
        if not isinstance(passed, bool):
            raise ValueError("outcomes need a boolean passed")
        runs += 1
        by_case.setdefault(case, []).append(passed)
    flaky: list[tuple[str, float]] = []
    always_failing: list[str] = []
    always_passing = 0
    single_run = 0
    for case, results in by_case.items():
        if len(results) == 1:
            single_run += 1
            continue
        rate = sum(results) / len(results)
        if rate == 1.0:
            always_passing += 1
        elif rate == 0.0:
            always_failing.append(case)
        else:
            flaky.append((case, rate))
    flaky.sort(key=lambda pair: (abs(pair[1] - 0.5), pair[0]))
    return FlakyCaseReport(
        cases=len(by_case),
        runs=runs,
        flaky=tuple(flaky),
        always_failing=tuple(sorted(always_failing)),
        always_passing=always_passing,
        single_run=single_run,
    )
