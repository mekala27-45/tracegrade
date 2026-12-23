"""Tool coverage report over trace tool usage.

A tool never called in traces is either dead catalog weight or a
capability the planner cannot find. Coverage compares catalog tools
against called tools and names uncalled tools and calls to tools
outside the catalog.

Names compare as supplied. A renamed tool reads as one uncalled
tool and one unknown call until records catch up.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCoverageReport:
    """Catalog tool usage shape across traces."""

    catalog_tools: int
    called_tools: int
    uncalled: tuple[str, ...] = ()
    unknown_calls: dict[str, int] = field(default_factory=dict)
    calls_by_tool: dict[str, int] = field(default_factory=dict)

    @property
    def coverage_share(self) -> float | None:
        if not self.catalog_tools:
            return None
        return (self.catalog_tools - len(self.uncalled)) / self.catalog_tools

    def to_dict(self) -> dict:
        return {
            "catalog_tools": self.catalog_tools,
            "called_tools": self.called_tools,
            "uncalled": list(self.uncalled),
            "coverage_share": self.coverage_share,
            "unknown_calls": self.unknown_calls,
            "calls_by_tool": self.calls_by_tool,
        }

    def to_markdown(self) -> str:
        return (
            "## Tool coverage\n\n"
            f"Catalog tools: {self.catalog_tools}. Uncalled: "
            f"{len(self.uncalled)}. Unknown called tools: "
            f"{len(self.unknown_calls)}.\n"
        )


def tool_coverage_report(
    traces: Iterable[Mapping[str, Any]],
    catalog: Iterable[str],
) -> ToolCoverageReport:
    """Compare called tools in traces against the catalog."""
    catalog_tools = {
        name.strip() for name in catalog if isinstance(name, str) and name.strip()
    }
    calls: dict[str, int] = {}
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
            if isinstance(tool, str) and tool.strip():
                label = tool.strip()
                calls[label] = calls.get(label, 0) + 1
    called = set(calls)
    return ToolCoverageReport(
        catalog_tools=len(catalog_tools),
        called_tools=len(called),
        uncalled=tuple(sorted(catalog_tools - called)),
        unknown_calls=dict(sorted(
            (name, count) for name, count in calls.items()
            if name not in catalog_tools
        )),
        calls_by_tool=dict(sorted(calls.items())),
    )
