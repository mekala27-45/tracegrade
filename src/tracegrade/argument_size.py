"""Argument size report over trace tool calls.

Oversized arguments are where context budgets and truncation bugs
live. A tool call carrying a whole document as one argument costs
tokens on every retry and fails differently when truncated. This
report folds canonical argument sizes by tool into totals, largest
calls, and calls past a size budget.

Sizes are canonical JSON bytes. Argument values never appear in the
report, only tool names and byte counts.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ArgumentSizeReport:
    """Argument byte shape across trace calls."""

    calls: int
    total_bytes: int
    median_bytes: float | None
    by_tool: dict[str, int] = field(default_factory=dict)
    over_budget: tuple[tuple[str, int], ...] = ()
    budget_bytes: int = 8192

    @property
    def over_budget_share(self) -> float | None:
        if not self.calls:
            return None
        return len(self.over_budget) / self.calls

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "total_bytes": self.total_bytes,
            "median_bytes": self.median_bytes,
            "by_tool": self.by_tool,
            "over_budget": [list(pair) for pair in self.over_budget],
            "over_budget_share": self.over_budget_share,
            "budget_bytes": self.budget_bytes,
        }

    def to_markdown(self) -> str:
        return (
            "## Argument size\n\n"
            f"Calls: {self.calls}. Total argument bytes: "
            f"{self.total_bytes}. Over budget {self.budget_bytes}: "
            f"{len(self.over_budget)}.\n"
        )


def argument_size_report(
    traces: Iterable[Mapping[str, Any]],
    *,
    budget_bytes: int = 8192,
) -> ArgumentSizeReport:
    """Fold canonical argument sizes by tool into budget measures."""
    if budget_bytes < 1:
        raise ValueError("budget_bytes must be at least 1")
    sizes: list[int] = []
    by_tool: dict[str, int] = {}
    over: list[tuple[str, int]] = []
    calls = 0
    for trace in traces:
        if not isinstance(trace, Mapping):
            raise ValueError("traces must be mappings")
        rows = trace.get("calls") or trace.get("turns") or []
        if not isinstance(rows, list):
            raise ValueError("trace calls must be a list")
        for call in rows:
            if not isinstance(call, Mapping):
                continue
            tool = call.get("tool", call.get("name"))
            if not isinstance(tool, str) or not tool.strip():
                continue
            calls += 1
            arguments = call.get("arguments", call.get("args", {}))
            try:
                canonical = json.dumps(arguments, sort_keys=True, default=str)
            except (TypeError, ValueError):
                canonical = repr(arguments)
            size = len(canonical.encode())
            sizes.append(size)
            by_tool[tool.strip()] = by_tool.get(tool.strip(), 0) + size
            if size > budget_bytes:
                over.append((tool.strip(), size))
    over.sort(key=lambda pair: -pair[1])
    return ArgumentSizeReport(
        calls=calls,
        total_bytes=sum(sizes),
        median_bytes=statistics.median(sizes) if sizes else None,
        by_tool=dict(sorted(by_tool.items())),
        over_budget=tuple(over),
        budget_bytes=budget_bytes,
    )
