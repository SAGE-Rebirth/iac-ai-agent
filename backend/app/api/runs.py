import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from typing import Annotated, Any, Literal

import structlog
from fastapi import APIRouter, Cookie, Header, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints, field_validator
from sqlalchemy import func, select

from app.agent.schemas import Format, Report, RunState
from app.api.deps import Db, Me, owned_connection, owned_run, rate_limit
from app.config import get_settings
from app.db.models import Artifact, Membership, Run, RunEvent, UserSession, ValidationReport, Workspace
from app.db.runs import MODE_CHANGED, TERMINAL, append_event, files_at, month_start, tokens_this_month
from app.db.session import transaction
from app.delivery.bundle import validation_markdown, zip_bundle
from app.delivery.github import DeliveryError, open_pull_request
from app.llm.demo import scenario_request
from app.security import decrypt, redact, token_digest
from app.sources.repo import SourceError, parse_repo_url

log = structlog.get_logger()
router = APIRouter(prefix="/runs", tags=["runs"])

# A stream ends after this long and the browser reconnects, which repeats the sign-in check. Runs
# waiting for answers never end on their own, so without it a stream could stay open forever.
STREAM_SECONDS = 15 * 60
# How often an open stream confirms that its session is still signed in and can see the run.
RECHECK_SECONDS = 30
POLL_SECONDS = 0.7


class PromptSource(BaseModel):
    kind: Literal["prompt"]


class RepoSource(BaseModel):
    kind: Literal["repo"]
    url: str = Field(max_length=200)
    connection_id: uuid.UUID | None = None

    @field_validator("url")
    @classmethod
    def github_only(cls, value: str) -> str:
        try:
            owner, repo = parse_repo_url(value)
        except SourceError as exc:
            raise ValueError(str(exc)) from exc
        return f"https://github.com/{owner}/{repo}"


class AwsSource(BaseModel):
    kind: Literal["aws"]
    connection_id: uuid.UUID


class RunIn(BaseModel):
    request: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=8000)]
    formats: list[Format] = Field(min_length=1, max_length=4)
    source: Annotated[PromptSource | RepoSource | AwsSource, Field(discriminator="kind")]

    @field_validator("formats")
    @classmethod
    def unique(cls, value: list[Format]) -> list[Format]:
        return [f for f in Format if f in value]


class AnswersIn(BaseModel):
    answers: dict[str, Annotated[str, Field(min_length=1, max_length=500)]] = Field(max_length=4)


class DecisionIn(BaseModel):
    approved: bool
    feedback: str = Field(default="", max_length=2000)


class PullRequestIn(BaseModel):
    repo_url: str = Field(max_length=200)
    connection_id: uuid.UUID


class RunSummary(BaseModel):
    id: uuid.UUID
    title: str
    status: str
    verdict: str | None
    phase: str
    source_kind: str
    formats: list[Format]
    llm_mode: str
    tokens: int
    created_at: datetime
    updated_at: datetime


class FileOut(BaseModel):
    path: str
    format: str
    revision: int
    content: str


class RevisionReport(BaseModel):
    revision: int
    report: Report


class RunDetail(RunSummary):
    request: str
    source: dict[str, Any]
    state: RunState
    error: str | None
    llm_calls: int
    cancel_requested: bool
    files: list[FileOut]
    reports: list[RevisionReport]


def _summary(run: Run) -> dict[str, Any]:
    return {
        "id": run.id, "title": run.title, "status": run.status, "verdict": run.verdict,
        "phase": run.state["phase"], "source_kind": run.source["kind"], "formats": run.state["formats"],
        "llm_mode": run.llm_mode, "tokens": run.tokens, "created_at": run.created_at,
        "updated_at": run.updated_at,
    }  # fmt: skip


def _detail(db: Db, run: Run) -> RunDetail:
    files = db.scalars(select(Artifact).where(Artifact.run_id == run.id).order_by(Artifact.path, Artifact.revision))
    reports = db.scalars(
        select(ValidationReport).where(ValidationReport.run_id == run.id).order_by(ValidationReport.revision)
    )
    state = RunState.model_validate(run.state)
    return RunDetail(
        **_summary(run), request=state.request, source=run.source, state=state, error=run.error,
        llm_calls=run.llm_calls, cancel_requested=run.cancel_requested,
        files=[FileOut(path=f.path, format=f.format, revision=f.revision, content=f.content) for f in files],
        reports=[RevisionReport(revision=r.revision, report=Report.model_validate(r.report)) for r in reports],
    )  # fmt: skip


def _continue(db: Db, run: Run, phase: str, event: str, message: str, **changes: Any) -> None:
    if run.llm_mode != get_settings().effective_llm_mode:
        raise HTTPException(409, MODE_CHANGED)
    # Tokens count toward the month a run was created in. Continuing an old run would spend tokens that
    # no allowance counts, so a run created on the 31st couldn't be used to get around the next one.
    if run.created_at < month_start():
        raise HTTPException(
            409, "This run is from an earlier month, so it can't continue. Cancel it and start a new run."
        )
    run.state = {**run.state, "phase": phase, **changes}
    run.status, run.error = "queued", None
    append_event(db, run, phase, event, {"message": message})


def _expect(run: Run, status: str, message: str) -> None:
    if run.status != status:
        raise HTTPException(409, message)


@router.post("", status_code=201)
def create(body: RunIn, db: Db, me: Me) -> RunSummary:
    rate_limit(f"run:{me.workspace.id}", 20, timedelta(minutes=10))
    mode = get_settings().effective_llm_mode
    if mode == "demo":
        if body.source.kind != "prompt":
            raise HTTPException(409, "Reading a repo or AWS account needs a Gemini key. Demo mode plays a sample.")
        # Store what the demo really answers, not a request it would ignore.
        body.request = scenario_request()

    # Lock the workspace so parallel requests can't slip past the quota together.
    workspace = db.scalars(select(Workspace).where(Workspace.id == me.workspace.id).with_for_update()).one()
    used = db.scalar(select(func.count()).where(Run.workspace_id == workspace.id, Run.created_at >= month_start()))
    if (used or 0) >= workspace.monthly_runs:
        raise HTTPException(402, f"This workspace has used its {workspace.monthly_runs} runs for the month.")
    if tokens_this_month(db, workspace.id) >= workspace.monthly_tokens:
        raise HTTPException(402, "This workspace has used its token allowance for the month.")

    if isinstance(body.source, AwsSource):
        if not owned_connection(db, me, body.source.connection_id, "aws").config["role_arn"]:
            raise HTTPException(409, "Finish setting up that AWS connection first.")
    elif isinstance(body.source, RepoSource) and body.source.connection_id:
        owned_connection(db, me, body.source.connection_id, "github")

    request = redact(body.request)
    title = request.splitlines()[0]
    run = Run(
        workspace_id=workspace.id, created_by=me.user.id, llm_mode=mode, source=body.source.model_dump(mode="json"),
        title=title if len(title) <= 100 else title[:97].rsplit(" ", 1)[0] + "...",
        status="queued", tokens=0, llm_calls=0, event_seq=0,
    )  # fmt: skip
    run.id = uuid.uuid4()
    run.state = RunState(run_id=str(run.id), formats=body.formats, request=request).model_dump(mode="json")
    db.add(run)
    db.flush()
    append_event(db, run, "ingest", "run_created", {"message": "Run created"})
    db.flush()
    return RunSummary(**_summary(run))


@router.get("")
def list_runs(db: Db, me: Me, before: datetime | None = None, limit: int = Query(30, ge=1, le=100)) -> list[RunSummary]:
    query = select(Run).where(Run.workspace_id == me.workspace.id)
    if before:
        query = query.where(Run.created_at < before)
    return [RunSummary(**_summary(r)) for r in db.scalars(query.order_by(Run.created_at.desc()).limit(limit))]


@router.get("/{run_id}")
def detail(run_id: uuid.UUID, db: Db, me: Me) -> RunDetail:
    return _detail(db, owned_run(db, me, run_id))


@router.delete("/{run_id}", status_code=204)
def delete(run_id: uuid.UUID, db: Db, me: Me) -> None:
    run = owned_run(db, me, run_id, lock=True)
    if run.status in ("queued", "running"):
        raise HTTPException(409, "Cancel this run before deleting it.")
    if run.created_at >= month_start():
        raise HTTPException(409, "Runs count toward this month's usage, so they can be deleted from next month.")
    db.delete(run)


@router.post("/{run_id}/answers")
def answer(run_id: uuid.UUID, body: AnswersIn, db: Db, me: Me) -> RunDetail:
    run = owned_run(db, me, run_id, lock=True)
    _expect(run, "awaiting_answers", "This run isn't waiting for answers.")
    spec = RunState.model_validate(run.state).spec
    questions = {q.id: q for q in spec.questions} if spec else {}
    if unknown := set(body.answers) - set(questions):
        raise HTTPException(422, f"Unknown questions: {sorted(unknown)}")
    answers = {q.text: redact(body.answers.get(i, q.default)) for i, q in questions.items()}
    _continue(db, run, "plan", "answers_given", "Answers saved", answers=answers)
    return _detail(db, run)


@router.post("/{run_id}/approve")
def decide(run_id: uuid.UUID, body: DecisionIn, db: Db, me: Me) -> RunDetail:
    run = owned_run(db, me, run_id, lock=True)
    _expect(run, "awaiting_approval", "This run isn't waiting for approval.")
    if body.approved:
        _continue(db, run, "generate", "plan_approved", f"Plan approved by {me.user.email}")
    else:
        feedback = redact(body.feedback.strip())
        if not feedback:
            raise HTTPException(422, "Say what should change.")
        if run.llm_mode == "demo":
            raise HTTPException(409, "The demo plan is fixed. Add a Gemini key to request changes.")
        _continue(db, run, "plan", "changes_requested", feedback,
                  plan_feedback=[*run.state["plan_feedback"], feedback])  # fmt: skip
    return _detail(db, run)


@router.post("/{run_id}/cancel")
def cancel(run_id: uuid.UUID, db: Db, me: Me) -> RunDetail:
    run = owned_run(db, me, run_id, lock=True)
    if run.status in TERMINAL:
        raise HTTPException(409, "This run has already finished.")
    if run.status == "running":
        run.cancel_requested = True  # the worker stops at the next step boundary
        append_event(db, run, run.state["phase"], "cancel_requested", {"message": "Stopping after this step"})
    else:
        run.status = "cancelled"
        append_event(db, run, run.state["phase"], "run_cancelled", {"message": "Cancelled"})
    return _detail(db, run)


@router.post("/{run_id}/retry")
def retry(run_id: uuid.UUID, db: Db, me: Me) -> RunDetail:
    run = owned_run(db, me, run_id, lock=True)
    _expect(run, "failed", "Only a failed run can be retried.")
    run.attempts, run.cancel_requested = 0, False
    _continue(db, run, run.state["phase"], "run_retried", f"Retrying from {run.state['phase']}")
    return _detail(db, run)


def _bundle(db: Db, run: Run) -> tuple[dict[str, str], str, RunState]:
    _expect(run, "completed", "This run hasn't finished yet.")
    state = RunState.model_validate(run.state)
    report = Report.model_validate(db.get_one(ValidationReport, (run.id, state.best_revision)).report)
    files = {f.path: f.content for f in files_at(db, run.id, state.best_revision)}
    return files, validation_markdown(state, report, demo=run.llm_mode == "demo"), state


@router.get("/{run_id}/export")
def export(run_id: uuid.UUID, db: Db, me: Me) -> Response:
    files, validation, _ = _bundle(db, owned_run(db, me, run_id))
    headers = {"Content-Disposition": f'attachment; filename="groundplan-{str(run_id)[:8]}.zip"'}
    return Response(zip_bundle(files, validation), media_type="application/zip", headers=headers)


@router.post("/{run_id}/pull-request")
def pull_request(run_id: uuid.UUID, body: PullRequestIn, db: Db, me: Me) -> dict[str, str]:
    rate_limit(f"pr:{me.workspace.id}", 10, timedelta(minutes=10))
    run = owned_run(db, me, run_id)
    files, validation, state = _bundle(db, run)
    token = decrypt(owned_connection(db, me, body.connection_id, "github").encrypted_secret or "")
    title = f"Add infrastructure: {state.spec.name if state.spec else run.title}"[:120]
    try:
        url = open_pull_request(body.repo_url, token, f"groundplan/{str(run.id)[:8]}", title, validation, files)
    except (DeliveryError, SourceError) as exc:
        raise HTTPException(422, str(exc)) from exc
    log.info("pull_request_opened", run_id=str(run.id), user_id=str(me.user.id), url=url)
    return {"url": url}


def _events_after(run_id: uuid.UUID, seq: int) -> tuple[list[dict[str, Any]], bool]:
    with transaction() as db:
        # Read the status first: events written before a terminal status are then always visible below.
        status = db.scalar(select(Run.status).where(Run.id == run_id))
        rows = db.scalars(
            select(RunEvent).where(RunEvent.run_id == run_id, RunEvent.seq > seq).order_by(RunEvent.seq).limit(200)
        ).all()
        events = [
            {"seq": e.seq, "step": e.step, "type": e.type, "payload": e.payload, "at": e.created_at.isoformat()}
            for e in rows
        ]
        return events, status is None or (status in TERMINAL and len(rows) < 200)


def _still_allowed(digest: str, run_id: uuid.UUID) -> bool:
    """The session is unexpired and its user can still see the run, for example after a sign-out."""
    with transaction() as db:
        found = db.scalar(
            select(func.count())
            .select_from(UserSession)
            .join(Membership, Membership.user_id == UserSession.user_id)
            .join(Run, Run.workspace_id == Membership.workspace_id)
            .where(UserSession.token_digest == digest, UserSession.expires_at > func.now(), Run.id == run_id)
        )
        return bool(found)


@router.get("/{run_id}/events")
def events(
    run_id: uuid.UUID, request: Request, db: Db, me: Me,
    last_event_id: Annotated[int, Header(ge=0)] = 0, after: Annotated[int, Query(ge=0)] = 0,
    groundplan_session: Annotated[str, Cookie()] = "",
) -> StreamingResponse:  # fmt: skip
    """Server-sent events from the stored log. A reconnect replays everything after Last-Event-ID."""
    owned_run(db, me, run_id)
    digest = token_digest(groundplan_session)

    async def stream() -> AsyncIterator[str]:
        seq, idle = max(last_event_id, after), 0
        loop = asyncio.get_running_loop()
        deadline, recheck = loop.time() + STREAM_SECONDS, loop.time() + RECHECK_SECONDS
        yield "retry: 2000\n\n"
        while not await request.is_disconnected():
            if loop.time() >= deadline:
                return  # no "end" event, so the browser reconnects and signs in again
            if loop.time() >= recheck:
                if not await asyncio.to_thread(_still_allowed, digest, run_id):
                    yield "event: end\ndata: {}\n\n"
                    return
                recheck = loop.time() + RECHECK_SECONDS
            batch, finished = await asyncio.to_thread(_events_after, run_id, seq)
            for event in batch:
                seq = event["seq"]
                yield f"id: {seq}\ndata: {json.dumps(event)}\n\n"
            if finished:
                yield "event: end\ndata: {}\n\n"
                return
            idle = 0 if batch else idle + 1
            if idle % 20 == 19:
                yield ": keep-alive\n\n"
            await asyncio.sleep(POLL_SECONDS)

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)
