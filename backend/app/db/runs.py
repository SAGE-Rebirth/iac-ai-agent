"""Durable run storage: job claiming, leases, checkpoints and the event log.

Workers own a run through a lease. Every write a worker makes is fenced by that lease, so a
worker that stalls past its expiry can't overwrite the work of whoever took over.
"""

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.dialects.postgresql import distinct_on, insert
from sqlalchemy.orm import Session

from app.agent.schemas import Format, Report, RunState
from app.db.models import Artifact, Run, RunEvent, ValidationReport, Workspace
from app.db.session import transaction

TERMINAL = {"completed", "failed", "cancelled"}
# A run is labelled demo or live for good, so it must never continue in the other mode.
MODE_CHANGED = "The server has switched between demo and live mode. Start a new run."


class LeaseLost(Exception):
    """Another worker owns this run now."""


@dataclass
class Checkpoint:
    state: RunState
    step: str
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    files: list[tuple[str, Format, str]] = field(default_factory=list)
    report: Report | None = None
    status: str = "running"
    verdict: str | None = None


def utcnow() -> datetime:
    return datetime.now(UTC)


def month_start() -> datetime:
    return utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def append_event(db: Session, run: Run, step: str, type_: str, payload: dict[str, Any]) -> None:
    """Caller must hold the row lock on `run`, which keeps sequence numbers gapless."""
    run.event_seq += 1
    db.add(RunEvent(run_id=run.id, seq=run.event_seq, step=step, type=type_, payload=payload))


def claim(owner: str, lease_seconds: int, max_attempts: int) -> uuid.UUID | None:
    with transaction() as db:
        run = db.scalar(
            select(Run)
            .where(or_(Run.status == "queued", and_(Run.status == "running", Run.lease_until < func.now())))
            .order_by(Run.updated_at)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if run is None:
            return None
        phase = run.state["phase"]
        if run.status == "running":  # its worker died mid-step
            run.attempts += 1
            if run.attempts >= max_attempts:
                run.status, run.lease_owner, run.lease_until = "failed", None, None
                run.error = f"The worker stopped {run.attempts} times during this step."
                append_event(db, run, phase, "run_failed", {"message": run.error})
                return None
            append_event(db, run, phase, "run_resumed", {"message": f"Resuming from {phase}"})
        run.status, run.lease_owner = "running", owner
        run.lease_until = utcnow() + timedelta(seconds=lease_seconds)
        return run.id


def extend_lease(run_id: uuid.UUID, owner: str, lease_seconds: int) -> bool:
    with transaction() as db:
        result = db.execute(
            update(Run)
            .where(Run.id == run_id, Run.lease_owner == owner, Run.status == "running")
            .values(lease_until=utcnow() + timedelta(seconds=lease_seconds), updated_at=Run.updated_at)
        )
        return bool(result.rowcount)  # type: ignore[attr-defined]


class RunStore:
    """A worker's view of the single run it has leased."""

    def __init__(self, run_id: uuid.UUID, owner: str) -> None:
        self.run_id = run_id
        self.owner = owner

    def _locked(self, db: Session) -> Run:
        run = db.scalar(select(Run).where(Run.id == self.run_id).with_for_update())
        if run is None or run.lease_owner != self.owner or run.status != "running":
            raise LeaseLost(str(self.run_id))
        return run

    def load(self) -> Run:
        with transaction() as db:
            return self._locked(db)

    def emit(self, step: str, type_: str, payload: dict[str, Any]) -> None:
        with transaction() as db:
            append_event(db, self._locked(db), step, type_, payload)

    def add_usage(self, tokens: int, calls: int) -> None:
        with transaction() as db:
            run = self._locked(db)
            run.tokens += tokens
            run.llm_calls += calls

    def budget(self) -> tuple[int, int]:
        """Tokens used by this run, and tokens the workspace has left this month."""
        with transaction() as db:
            run = self._locked(db)
            workspace = db.get_one(Workspace, run.workspace_id)
            used = tokens_this_month(db, run.workspace_id)
            return run.tokens, workspace.monthly_tokens - used

    def commit(self, cp: Checkpoint) -> None:
        """Save a step's outputs, its events and the next phase in one transaction."""
        with transaction() as db:
            run = self._locked(db)
            for path, fmt, content in cp.files:
                row = insert(Artifact).values(
                    id=uuid.uuid4(), run_id=run.id, path=path, format=fmt.value,
                    revision=cp.state.revision, content=content,
                )  # fmt: skip
                db.execute(
                    row.on_conflict_do_update(
                        index_elements=["run_id", "path", "revision"],
                        set_={"content": row.excluded.content},
                    )
                )
            if cp.report is not None:
                report = insert(ValidationReport).values(
                    run_id=run.id, revision=cp.state.revision, report=cp.report.model_dump(mode="json")
                )
                db.execute(
                    report.on_conflict_do_update(
                        index_elements=["run_id", "revision"], set_={"report": report.excluded.report}
                    )
                )
            for type_, payload in cp.events:
                append_event(db, run, cp.step, type_, payload)
            run.state = cp.state.model_dump(mode="json")
            run.attempts = 0
            run.status = cp.status
            if run.cancel_requested and cp.status.startswith("awaiting"):
                run.status = "cancelled"  # the next boundary check would only come after the user answers
                append_event(db, run, cp.step, "run_cancelled", {"message": "Cancelled"})
            run.verdict = cp.verdict or run.verdict
            if cp.status != "running":
                run.lease_owner = run.lease_until = None

    def finish(self, step: str, status: str, type_: str, message: str) -> None:
        """Stop without advancing the phase, so a retry repeats only the unfinished step."""
        with transaction() as db:
            run = self._locked(db)
            if run.cancel_requested:
                status, type_, message = "cancelled", "run_cancelled", "Cancelled"
            run.status, run.lease_owner, run.lease_until = status, None, None
            run.error = message if status == "failed" else None
            append_event(db, run, step, type_, {"message": message})

    def files_at(self, revision: int) -> dict[str, tuple[Format, str]]:
        with transaction() as db:
            return {a.path: (Format(a.format), a.content) for a in files_at(db, self.run_id, revision)}

    def report_at(self, revision: int) -> Report:
        with transaction() as db:
            row = db.get_one(ValidationReport, (self.run_id, revision))
            return Report.model_validate(row.report)


def files_at(db: Session, run_id: uuid.UUID, revision: int) -> list[Artifact]:
    """The full file set at a revision: the newest version of each path up to it."""
    return list(
        db.scalars(
            select(Artifact)
            .where(Artifact.run_id == run_id, Artifact.revision <= revision)
            .ext(distinct_on(Artifact.path))
            .order_by(Artifact.path, Artifact.revision.desc())
        )
    )


def tokens_this_month(db: Session, workspace_id: uuid.UUID) -> int:
    total = select(func.coalesce(func.sum(Run.tokens), 0)).where(
        Run.workspace_id == workspace_id, Run.created_at >= month_start()
    )
    return int(db.scalar(total) or 0)
