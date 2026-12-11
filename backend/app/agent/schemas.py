"""Typed contracts between agents, validators, the API and the UI."""

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Format(StrEnum):
    terraform = "terraform"
    cloudformation = "cloudformation"
    kubernetes = "kubernetes"
    github_actions = "github_actions"


_NAME = r"[a-z0-9][a-z0-9_\-]*"
PATH_RULES: dict[Format, re.Pattern[str]] = {
    Format.terraform: re.compile(rf"terraform/{_NAME}\.tf"),
    Format.cloudformation: re.compile(rf"cloudformation/{_NAME}\.ya?ml"),
    Format.kubernetes: re.compile(rf"kubernetes/{_NAME}\.ya?ml"),
    Format.github_actions: re.compile(rf"\.github/workflows/{_NAME}\.ya?ml"),
}


def path_allowed(path: str, fmt: Format) -> bool:
    return len(path) <= 120 and PATH_RULES[fmt].fullmatch(path) is not None


class SourceBrief(BaseModel):
    """What the Source Analyst learned from a repo or account."""

    summary: str
    runtime: str = Field(description="Languages, frameworks and entry points, or 'unknown'")
    needs: list[str] = Field(description="Infrastructure needs, each backed by evidence")
    evidence: list[str] = Field(description="File paths or resource ids that support the needs")


class Component(BaseModel):
    id: str
    name: str
    service: str = Field(description="Concrete service, e.g. 'Amazon ECS on Fargate'")
    purpose: str


class Question(BaseModel):
    id: str
    text: str
    why: str = Field(description="What changes depending on the answer")
    options: list[str]
    default: str


class EnvironmentSpec(BaseModel):
    name: str
    summary: str
    region: str
    components: list[Component]
    constraints: list[str]
    questions: list[Question] = Field(description="At most 4; only those that change the design")


class PlanResource(BaseModel):
    id: str
    name: str
    type: str = Field(description="e.g. 'aws_db_instance' or 'Deployment'")
    format: Format
    layer: Literal["edge", "compute", "data", "network", "security", "delivery"]
    purpose: str
    file: str
    depends_on: list[str] = Field(description="Ids of other resources in this plan")


class PlannedFile(BaseModel):
    path: str
    format: Format
    purpose: str


class Plan(BaseModel):
    summary: str
    resources: list[PlanResource]
    files: list[PlannedFile]
    assumptions: list[str]
    trade_offs: list[str]
    cost_drivers: list[str] = Field(description="What will dominate the bill; no invented prices")


class FileContent(BaseModel):
    path: str
    content: str


class FileSet(BaseModel):
    files: list[FileContent]
    notes: str = Field(description="One or two sentences on what was written or changed, and why")


class ReviewItem(BaseModel):
    severity: Literal["high", "medium", "low"]
    area: Literal["security", "cost", "reliability", "operations"]
    title: str
    detail: str
    file: str | None = None


class Review(BaseModel):
    summary: str
    items: list[ReviewItem]


class Finding(BaseModel):
    tool: str
    rule: str
    severity: Literal["error", "warning"]
    message: str
    file: str
    line: int | None = None


class ToolResult(BaseModel):
    tool: str
    format: Format
    status: Literal["passed", "failed", "not_run"]
    detail: str = ""


class Report(BaseModel):
    tools: list[ToolResult]
    findings: list[Finding]
    # Files the validator reformatted. Line numbers in `findings` refer to these versions.
    formatted: list[FileContent] = Field(default=[], exclude=True)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def clean(self) -> bool:
        """True only when every required tool ran and passed. A missing tool is never a pass."""
        return bool(self.tools) and all(t.status == "passed" for t in self.tools) and not self.errors


Phase = Literal[
    "ingest", "clarify", "plan", "generate", "validate", "repair", "review", "deliver",
    "wait_answers", "wait_approval", "done",
]  # fmt: skip


class RunState(BaseModel):
    """Checkpointed after every step. `phase` is always the next step to execute."""

    run_id: str = ""
    phase: Phase = "ingest"
    formats: list[Format] = []
    request: str = ""
    brief: SourceBrief | None = None
    spec: EnvironmentSpec | None = None
    answers: dict[str, str] = {}
    plan: Plan | None = None
    plan_feedback: list[str] = []
    generated: list[Format] = []
    revision: int = 0
    best_revision: int = 0
    best_errors: int | None = None
    best_missing: int = 0  # validators that didn't run on the best revision
    repairs: int = 0
    review: Review | None = None
