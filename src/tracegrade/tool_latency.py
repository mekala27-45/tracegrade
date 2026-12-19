"""Tool latency report over trace call durations.

Turn count says how long a trace ran in steps. Latency says where
the wall clock went. This report folds call durations by tool into
median and tail latency, total time share, and the slowest single
calls, so optimization starts at the tool carrying the clock.

Durations are milliseconds as recorded. Calls without a duration
count apart, never as zero, because a missing duration treated as
instant hides exactly the calls worth finding.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolLatency:
    """Duration shape for one tool."""

    tool: str
    calls: int
    median_ms: float
    p90_ms: float
    total_ms: float

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "calls": self.calls,
            "median_ms": self.median_ms,
            "p90_ms": self.p90_ms,
            "total_ms": self.total_ms,
        }


@dataclass(frozen=True)
class ToolLatencyReport:
    """Latency shape across tools in a trace cohort."""

    calls: int
    undated_calls: int
    tools: tuple[ToolLatency, ...] = field(default_factory=tuple)

    @property
    def total_ms(self) -> float:
        return sum(tool.total_ms for tool in self.tools)

    @property
    def slowest_tool(self) -> str | None:
        return self.tools[0].tool if self.tools else None

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "undated_calls": self.undated_calls,
            "total_ms": self.total_ms,
            "slowest_tool": self.slowest_tool,
            "tools": [tool.to_dict() for tool in self.tools],
        }

    def to_markdown(self) -> str:
        return (
            "## Tool latency\n\n"
            f"Calls: {self.calls}. Without duration: {self.undated_calls}. "
            f"Slowest tool by total time: {self.slowest_tool}.\n"
        )


def _duration(call: Mapping[str, Any]) -> float | None:
    value = call.get("duration_ms", call.get("latency_ms"))
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def tool_latency_report(
    traces: Iterable[Mapping[str, Any]],
) -> ToolLatencyReport:
    """Fold call durations by tool into latency measures."""
    durations: dict[str, list[float]] = {}
    calls = 0
    undated = 0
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
            duration = _duration(call)
            if duration is None:
                undated += 1
                continue
            durations.setdefault(tool.strip(), []).append(duration)
    tools = []
    for tool, values in durations.items():
        ordered = sorted(values)
        index = min(int(0.9 * len(ordered)), len(ordered) - 1)
        tools.append(ToolLatency(
            tool=tool,
            calls=len(values),
            median_ms=statistics.median(values),
            p90_ms=ordered[index],
            total_ms=sum(values),
        ))
    tools.sort(key=lambda item: -item.total_ms)
    return ToolLatencyReport(calls, undated, tuple(tools))
