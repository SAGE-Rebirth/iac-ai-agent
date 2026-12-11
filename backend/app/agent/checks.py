"""Deterministic checks on agent output. Failures go back to the agent through CrewAI guardrails."""

import re
from collections.abc import Iterable

from app.agent.schemas import EnvironmentSpec, FileSet, Format, Plan, path_allowed
from app.security import contains_credential

MAX_FILE_BYTES = 60_000
# Comments and metadata that switch validators off. Passing has to mean the checks really ran.
SUPPRESSION = re.compile(r"checkov:skip|bridgecrew:skip|checkov\.io/skip|cfn-lint\s*:|cfn-lint-disable", re.I)


def _duplicates(values: Iterable[str]) -> set[str]:
    seen: set[str] = set()
    return {v for v in values if v in seen or seen.add(v)}  # type: ignore[func-returns-value]


def check_spec(spec: EnvironmentSpec) -> str | None:
    if len(spec.questions) > 4:
        return "Ask at most 4 questions."
    if dupes := _duplicates(q.id for q in spec.questions):
        return f"Question ids must be unique: {sorted(dupes)}"
    for q in spec.questions:
        if not 2 <= len(q.options) <= 4 or q.default not in q.options:
            return f"Question {q.id} needs 2 to 4 options and a default that is one of them."
    return None


def check_plan(plan: Plan, formats: list[Format]) -> str | None:
    paths = {f.path: f.format for f in plan.files}
    problems = [f"{p} isn't an allowed {fmt} path" for p, fmt in paths.items() if not path_allowed(p, fmt)]
    if len(paths) != len(plan.files):
        problems.append("file paths must be unique")
    if set(paths.values()) != set(formats):
        problems.append(f"files must cover exactly these formats: {[f.value for f in formats]}")
    if len(plan.files) > 25 or len(plan.resources) > 80:
        problems.append("keep the plan to 25 files and 80 resources")
    ids = {r.id for r in plan.resources}
    if not ids:
        problems.append("list at least one resource")
    if dupes := _duplicates(r.id for r in plan.resources):
        problems.append(f"resource ids must be unique: {sorted(dupes)}")
    for r in plan.resources:
        if paths.get(r.file) != r.format:
            problems.append(f"resource {r.id} must use a planned {r.format} file")
        if unknown := set(r.depends_on) - ids:
            problems.append(f"resource {r.id} depends on unknown ids {sorted(unknown)}")
    return "Fix the plan: " + "; ".join(problems[:10]) if problems else None


def check_files(files: FileSet, allowed: set[str], *, require_all: bool) -> str | None:
    paths = [f.path for f in files.files]
    if _duplicates(paths):
        return "Return each file once."
    if extra := set(paths) - allowed:
        return f"Return only these paths: {sorted(allowed)}. Unexpected: {sorted(extra)}"
    if require_all and (missing := allowed - set(paths)):
        return f"These planned files are missing: {sorted(missing)}"
    if not paths:
        return "Return at least one changed file."
    for f in files.files:
        if not f.content.strip() or len(f.content.encode()) > MAX_FILE_BYTES:
            return f"{f.path} must be non-empty and under {MAX_FILE_BYTES} bytes."
        if SUPPRESSION.search(f.content):
            return f"{f.path} suppresses a validator. Fix the cause instead."
        if contains_credential(f.content):
            return f"{f.path} contains a literal credential. Reference a secret instead."
    return None
