"""Scores the agent on fixed scenarios: python -m app.evals scenarios.yaml

Each scenario goes through the real Flow and validators, with default answers and automatic plan
approval. `expect` patterns are searched for in the delivered code, so a run can't score well by
producing valid files that ignore the request.
"""

import json
import re
import sys
import threading
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from sqlalchemy import select

from app.agent.flow import Validate
from app.agent.schemas import Format, RunState
from app.config import get_settings
from app.db.models import Run, User, Workspace
from app.db.runs import files_at, utcnow
from app.db.session import transaction
from app.validation import validate_files
from app.worker import execute

EMAIL = "evals@localhost"


class Scenario(BaseModel):
    id: str
    request: str
    formats: list[Format]
    expect: list[str]


class Result(BaseModel):
    id: str
    status: str
    verdict: str | None
    first_draft_clean: bool
    repairs: int
    missing: list[str]
    tokens: int
    seconds: int

    @property
    def passed(self) -> bool:
        return self.verdict == "validated" and not self.missing


def _create(scenario: Scenario) -> uuid.UUID:
    with transaction() as db:
        user = db.scalar(select(User).where(User.email == EMAIL))
        if user is None:
            user = User(email=EMAIL, password_hash="!")  # noqa: S106  # not a valid hash, so nobody can sign in
            db.add(user)
        workspace = Workspace(name=f"evals {scenario.id}"[:120], monthly_runs=1, monthly_tokens=10**9)
        db.add(workspace)
        db.flush()
        run_id = uuid.uuid4()
        state = RunState(run_id=str(run_id), formats=scenario.formats, request=scenario.request)
        run = Run(
            id=run_id, workspace_id=workspace.id, created_by=user.id, title=f"Eval: {scenario.id}"[:160],
            status="cancelled", llm_mode=get_settings().effective_llm_mode, source={"kind": "prompt"},
            state=state.model_dump(mode="json"), tokens=0, llm_calls=0, event_seq=0,
        )  # fmt: skip
        db.add(run)
        return run_id


def _lease(run_id: uuid.UUID, owner: str, changes: dict[str, Any]) -> None:
    """Take the run directly, so the normal workers never see it as queued."""
    with transaction() as db:
        run = db.get_one(Run, run_id, with_for_update=True)
        run.state = {**run.state, **changes}
        run.status, run.lease_owner = "running", owner
        run.lease_until = utcnow() + timedelta(days=365)


def evaluate(scenario: Scenario, validate: Validate = validate_files) -> Result:
    started, run_id, owner = time.monotonic(), _create(scenario), f"evals:{uuid.uuid4().hex[:8]}"
    changes: dict[str, Any] = {}
    while True:
        _lease(run_id, owner, changes)
        execute(run_id, owner, threading.Event(), validate)
        with transaction() as db:
            run = db.get_one(Run, run_id)
            state = RunState.model_validate(run.state)
            if run.status == "awaiting_answers" and state.spec:
                changes = {"phase": "plan", "answers": {q.text: q.default for q in state.spec.questions}}
                continue
            if run.status == "awaiting_approval":
                changes = {"phase": "generate"}
                continue
            code = "\n".join(f.content for f in files_at(db, run_id, state.best_revision))
            return Result(
                id=scenario.id, status=run.status, verdict=run.verdict, repairs=state.repairs,
                first_draft_clean=run.verdict == "validated" and state.repairs == 0,
                missing=[p for p in scenario.expect if not re.search(p, code)],
                tokens=run.tokens, seconds=round(time.monotonic() - started),
            )  # fmt: skip


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python -m app.evals scenarios.yaml", file=sys.stderr)
        return 2
    if get_settings().effective_llm_mode == "demo":
        print("Evals need GEMINI_API_KEY: scoring scripted replies would mean nothing.", file=sys.stderr)
        return 2
    scenarios = [Scenario.model_validate(s) for s in yaml.safe_load(Path(sys.argv[1]).read_text())]
    results = []
    for scenario in scenarios:
        result = evaluate(scenario)
        results.append(result)
        print(json.dumps({"passed": result.passed, **result.model_dump()}), flush=True)
    total = len(results)
    summary = {
        "model": get_settings().llm_model,
        "passed": f"{sum(r.passed for r in results)}/{total}",
        "validated": f"{sum(r.verdict == 'validated' for r in results)}/{total}",
        "first_draft_clean": f"{sum(r.first_draft_clean for r in results)}/{total}",
        "mean_repairs": round(sum(r.repairs for r in results) / total, 2),
        "mean_tokens": round(sum(r.tokens for r in results) / total),
        "mean_seconds": round(sum(r.seconds for r in results) / total),
    }
    print(json.dumps({"summary": summary}, indent=2))
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
