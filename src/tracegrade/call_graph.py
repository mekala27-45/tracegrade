"""Tool call transition graph over a cohort of traces.

Per trace grading says whether each run followed the golden path. The
cohort graph says how tools actually follow each other across runs:
which transitions dominate, which tools only ever appear as dead ends,
and which expected handoffs never happen. That shape is where a
missing prerequisite or a planner loop shows up before it fails a
single graded case.

The report reads trace dicts in the same shape the grader loads, with
turns carrying calls by name. Argument values stay out. Only tool
names and order are counted, so the graph can be shared without
sharing what the calls contained.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CallGraphReport:
    """Tool transition counts and shape findings over many traces."""

    traces: int
    total_calls: int
    tool_counts: dict[str, int] = field(default_factory=dict)
    transitions: dict[str, dict[str, int]] = field(default_factory=dict)
    entry_tools: dict[str, int] = field(default_factory=dict)
    exit_tools: dict[str, int] = field(default_factory=dict)
    self_loops: dict[str, int] = field(default_factory=dict)
    missing_expected: tuple[tuple[str, str], ...] = ()

    @property
    def dead_ends(self) -> tuple[str, ...]:
        return tuple(sorted(
            tool for tool in self.tool_counts
            if tool not in self.transitions and self.exit_tools.get(tool, 0) > 0
        ))

    def top_transitions(self, limit: int = 10) -> tuple[tuple[str, str, int], ...]:
        flat = [
            (source, target, count)
            for source, targets in self.transitions.items()
            for target, count in targets.items()
        ]
        flat.sort(key=lambda item: (-item[2], item[0], item[1]))
        return tuple(flat[:limit])

    def to_dict(self) -> dict:
        return {
            "traces": self.traces,
            "total_calls": self.total_calls,
            "tool_counts": self.tool_counts,
            "transitions": self.transitions,
            "entry_tools": self.entry_tools,
            "exit_tools": self.exit_tools,
            "self_loops": self.self_loops,
            "dead_ends": list(self.dead_ends),
            "missing_expected": [list(pair) for pair in self.missing_expected],
            "top_transitions": [list(item) for item in self.top_transitions()],
        }

    def to_markdown(self) -> str:
        lines = [
            "## Tool call graph",
            "",
            f"Traces: {self.traces}. Calls: {self.total_calls}. "
            f"Tools: {len(self.tool_counts)}. Dead ends: {len(self.dead_ends)}.",
            "",
        ]
        for source, target, count in self.top_transitions(5):
            lines.append(f"- {source} to {target}: {count}")
        return "\n".join(lines) + "\n"


def _call_names(trace: Mapping[str, Any]) -> list[str]:
    if not isinstance(trace, Mapping):
        raise ValueError("traces must be mappings")
    turns = trace.get("turns")
    if not isinstance(turns, list):
        raise ValueError("trace needs a turns list")
    names: list[str] = []
    for turn in turns:
        if not isinstance(turn, Mapping):
            continue
        calls = turn.get("calls") or []
        if not isinstance(calls, list):
            continue
        for call in calls:
            if isinstance(call, Mapping) and isinstance(call.get("name"), str):
                names.append(call["name"])
            elif isinstance(call, str):
                names.append(call)
    return names


def call_graph_report(
    traces: Iterable[Mapping[str, Any]],
    *,
    expected_transitions: Iterable[tuple[str, str]] = (),
) -> CallGraphReport:
    """Count tool transitions across traces and name missing handoffs."""
    tool_counts: dict[str, int] = {}
    transitions: dict[str, dict[str, int]] = {}
    entry_tools: dict[str, int] = {}
    exit_tools: dict[str, int] = {}
    self_loops: dict[str, int] = {}
    trace_count = 0
    total_calls = 0
    for trace in traces:
        names = _call_names(trace)
        trace_count += 1
        total_calls += len(names)
        if not names:
            continue
        entry_tools[names[0]] = entry_tools.get(names[0], 0) + 1
        exit_tools[names[-1]] = exit_tools.get(names[-1], 0) + 1
        for name in names:
            tool_counts[name] = tool_counts.get(name, 0) + 1
        for source, target in zip(names, names[1:], strict=False):
            bucket = transitions.setdefault(source, {})
            bucket[target] = bucket.get(target, 0) + 1
            if source == target:
                self_loops[source] = self_loops.get(source, 0) + 1
    missing = tuple(sorted({
        (str(source), str(target))
        for source, target in expected_transitions
        if transitions.get(str(source), {}).get(str(target), 0) == 0
    }))
    return CallGraphReport(
        traces=trace_count,
        total_calls=total_calls,
        tool_counts=dict(sorted(tool_counts.items())),
        transitions={k: dict(sorted(v.items())) for k, v in sorted(transitions.items())},
        entry_tools=dict(sorted(entry_tools.items())),
        exit_tools=dict(sorted(exit_tools.items())),
        self_loops=dict(sorted(self_loops.items())),
        missing_expected=missing,
    )
