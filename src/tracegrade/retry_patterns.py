"""Retry pattern report over trace tool calls.

Retries are where agent cost hides. The same tool called three
times with the same arguments is a loop. The same tool called with
changing arguments is search. This report separates the two: exact
repeat calls, tool level retry counts, and traces whose call count
is mostly repeats.

Argument identity uses a hash of the canonical argument shape, so
argument values never appear in the report.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetryPatternReport:
    """Repeat call shape across traces."""

    traces: int
    calls: int
    exact_repeats: int
    repeats_by_tool: dict[str, int] = field(default_factory=dict)
    loop_heavy_traces: tuple[str, ...] = ()

    @property
    def repeat_share(self) -> float | None:
        if not self.calls:
            return None
        return self.exact_repeats / self.calls

    def to_dict(self) -> dict:
        return {
            "traces": self.traces,
            "calls": self.calls,
            "exact_repeats": self.exact_repeats,
            "repeat_share": self.repeat_share,
            "repeats_by_tool": self.repeats_by_tool,
            "loop_heavy_traces": list(self.loop_heavy_traces),
        }

    def to_markdown(self) -> str:
        share = self.repeat_share
        share_text = "n/a" if share is None else f"{share:.1%}"
        return (
            "## Retry patterns\n\n"
            f"Traces: {self.traces}. Calls: {self.calls}. "
            f"Exact repeats: {self.exact_repeats} ({share_text}). "
            f"Loop heavy traces: {len(self.loop_heavy_traces)}.\n"
        )


def _call_key(call: Mapping[str, Any]) -> tuple[str, str]:
    tool = call.get("tool", call.get("name"))
    name = tool.strip() if isinstance(tool, str) and tool.strip() else "unknown"
    arguments = call.get("arguments", call.get("args", {}))
    try:
        canonical = json.dumps(arguments, sort_keys=True, default=str)
    except (TypeError, ValueError):
        canonical = repr(arguments)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    return name, digest


def retry_pattern_report(
    traces: Iterable[Mapping[str, Any]],
    *,
    loop_share: float = 0.5,
) -> RetryPatternReport:
    """Fold trace calls into exact repeat and loop measures."""
    if not 0.0 < loop_share <= 1.0:
        raise ValueError("loop_share must be within (0, 1]")
    total_traces = 0
    total_calls = 0
    exact_repeats = 0
    repeats_by_tool: dict[str, int] = {}
    loop_heavy: list[str] = []
    for trace in traces:
        if not isinstance(trace, Mapping):
            raise ValueError("traces must be mappings")
        total_traces += 1
        calls = trace.get("calls") or trace.get("turns") or []
        if not isinstance(calls, list):
            raise ValueError("trace calls must be a list")
        seen: set[tuple[str, str]] = set()
        trace_repeats = 0
        trace_calls = 0
        for call in calls:
            if not isinstance(call, Mapping):
                continue
            if "tool" not in call and "name" not in call:
                continue
            trace_calls += 1
            key = _call_key(call)
            if key in seen:
                trace_repeats += 1
                repeats_by_tool[key[0]] = repeats_by_tool.get(key[0], 0) + 1
            seen.add(key)
        total_calls += trace_calls
        exact_repeats += trace_repeats
        if trace_calls and trace_repeats / trace_calls >= loop_share:
            identifier = trace.get("id", trace.get("trace_id"))
            loop_heavy.append(str(identifier) if identifier is not None else "unknown")
    return RetryPatternReport(
        traces=total_traces,
        calls=total_calls,
        exact_repeats=exact_repeats,
        repeats_by_tool=dict(sorted(repeats_by_tool.items())),
        loop_heavy_traces=tuple(sorted(loop_heavy)),
    )
