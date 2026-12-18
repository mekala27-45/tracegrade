"""State churn report over trace turns.

Grading checks final state and per turn matches. It does not show how
much state flapped on the way there. A key written five times with
alternating values is a planner arguing with itself, even when the
final value lands right. This report counts value changes per state
key across trace turns, names flapping keys whose value revisits an
earlier value, and ranks keys by churn.

State values stay out of the output. Keys and change counts only, so
the report can be shared without sharing what the state contained.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class KeyChurn:
    """Change counts for one state key across traces."""

    key: str
    changes: int
    traces: int
    flapping_traces: int

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "changes": self.changes,
            "traces": self.traces,
            "flapping_traces": self.flapping_traces,
        }


@dataclass(frozen=True)
class StateChurnReport:
    """State key churn shape over a trace cohort."""

    traces: int
    keys: tuple[KeyChurn, ...] = field(default_factory=tuple)

    @property
    def flapping_keys(self) -> tuple[str, ...]:
        return tuple(key.key for key in self.keys if key.flapping_traces)

    def to_dict(self) -> dict:
        return {
            "traces": self.traces,
            "keys": [key.to_dict() for key in self.keys],
            "flapping_keys": list(self.flapping_keys),
        }

    def to_markdown(self) -> str:
        lines = [
            "## State churn",
            "",
            f"Traces: {self.traces}. State keys: {len(self.keys)}. "
            f"Flapping keys: {len(self.flapping_keys)}.",
            "",
        ]
        for key in self.keys[:5]:
            lines.append(f"- {key.key}: {key.changes} changes")
        return "\n".join(lines) + "\n"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def state_churn_report(traces: Iterable[Mapping[str, Any]]) -> StateChurnReport:
    """Count state value changes and flapping keys across traces."""
    changes: dict[str, int] = {}
    traces_with_key: dict[str, int] = {}
    flapping: dict[str, int] = {}
    trace_count = 0
    for trace in traces:
        if not isinstance(trace, Mapping):
            raise ValueError("traces must be mappings")
        turns = trace.get("turns")
        if not isinstance(turns, list):
            raise ValueError("trace needs a turns list")
        trace_count += 1
        history: dict[str, list[str]] = {}
        for turn in turns:
            if not isinstance(turn, Mapping):
                continue
            state = turn.get("state")
            if not isinstance(state, Mapping):
                continue
            for key, value in state.items():
                history.setdefault(str(key), []).append(_canonical(value))
        for key, values in history.items():
            traces_with_key[key] = traces_with_key.get(key, 0) + 1
            key_changes = sum(
                1 for before, after in zip(values, values[1:], strict=False)
                if before != after
            )
            changes[key] = changes.get(key, 0) + key_changes
            seen: set[str] = set()
            flapped = False
            previous = None
            for value in values:
                if value != previous and value in seen:
                    flapped = True
                seen.add(value)
                previous = value
            if flapped:
                flapping[key] = flapping.get(key, 0) + 1
    keys = tuple(sorted(
        (
            KeyChurn(key, changes.get(key, 0), traces_with_key[key], flapping.get(key, 0))
            for key in traces_with_key
        ),
        key=lambda item: (-item.changes, item.key),
    ))
    return StateChurnReport(trace_count, keys)
