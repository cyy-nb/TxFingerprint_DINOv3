from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    category: str
    description: str
    inputs: tuple[str, ...]
    requires_confirmation: bool
    implemented: bool = False


TOOL_SPECS = (
    ToolSpec(
        name="pipeline.plan",
        category="pipeline",
        description="Build a dry-run plan for the fixed end-to-end pipeline.",
        inputs=("request", "preset", "run_root"),
        requires_confirmation=False,
        implemented=True,
    ),
    ToolSpec(
        name="pipeline.run",
        category="pipeline",
        description="Execute the fixed end-to-end pipeline after approval.",
        inputs=("plan_id", "approval_token"),
        requires_confirmation=True,
        implemented=True,
    ),
    ToolSpec(
        name="stage.plan",
        category="stage",
        description="Build a dry-run plan for one named stage and its prerequisites.",
        inputs=("request", "stage", "paths"),
        requires_confirmation=False,
        implemented=True,
    ),
    ToolSpec(
        name="stage.run",
        category="stage",
        description="Execute one stage and any approved upstream prerequisites.",
        inputs=("plan_id", "approval_token"),
        requires_confirmation=True,
        implemented=True,
    ),
    ToolSpec(
        name="contracts.check",
        category="evidence",
        description="Run the applicable dataset, result, or report contract checks.",
        inputs=("artifact_kind", "path"),
        requires_confirmation=False,
        implemented=True,
    ),
    ToolSpec(
        name="artifacts.list",
        category="evidence",
        description="List expected and observed artifacts for a run.",
        inputs=("run_id",),
        requires_confirmation=False,
        implemented=True,
    ),
    ToolSpec(
        name="artifacts.hash",
        category="evidence",
        description="Compute SHA256 hashes for selected run artifacts.",
        inputs=("run_id", "paths"),
        requires_confirmation=False,
        implemented=True,
    ),
    ToolSpec(
        name="report.read",
        category="report",
        description="Read the generated markdown report and summarize engineering evidence.",
        inputs=("run_id",),
        requires_confirmation=False,
    ),
)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools = {tool.name: tool for tool in TOOL_SPECS}

    def list(self) -> list[dict[str, object]]:
        return [asdict(tool) for tool in self._tools.values()]

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError as error:
            raise KeyError(f"unknown tool: {name}") from error

    def require(self, name: str) -> ToolSpec:
        tool = self.get(name)
        if not tool.implemented:
            raise NotImplementedError(f"tool is registered but not implemented: {name}")
        return tool
