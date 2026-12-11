"""The agent workflow, as a CrewAI Flow.

    ingest -> clarify -> (answers) -> plan -> (approval) -> generate -> validate -> review -> deliver
                                                                          ^   |
                                                                          +- repair

`state.phase` names the next step and `dispatch` routes to it, so starting, resuming after a crash
and continuing after a user decision are all the same operation. Each step commits its outputs and
the next phase together. Agents propose; only `validate`, which has no agent, decides what passes.
"""

from collections.abc import Callable

from crewai.flow.flow import Flow, listen, or_, router, start

from app.agent.checks import check_files, check_plan, check_spec
from app.agent.crews import Generated, role_for, run_agent
from app.agent.schemas import (
    EnvironmentSpec,
    FileSet,
    Format,
    Plan,
    Report,
    Review,
    RunState,
)
from app.config import get_settings
from app.db.runs import Checkpoint, RunStore
from app.llm.factory import CallContext
from app.sources.ingest import ingest_source

Validate = Callable[[dict[str, tuple[Format, str]]], Report]


class Interrupted(Exception):
    """Raised between steps, when nothing is half done."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class GroundplanFlow(Flow[RunState]):
    def __init__(self, store: RunStore, validate: Validate, stop_requested: Callable[[], bool] = lambda: False) -> None:
        super().__init__(suppress_flow_events=True, tracing=False)
        self._store = store
        self._validate = validate
        self._stop_requested = stop_requested

    # Control flow

    @start()
    def enter(self) -> None:
        """Entry point for new and resumed runs alike."""

    @router(or_(enter, "advance"))
    def dispatch(self) -> str:
        phase = self.state.phase
        if phase in ("wait_answers", "wait_approval", "done"):
            return "pause"
        if self._stop_requested():
            raise Interrupted("shutdown")
        if self._store.load().cancel_requested:
            raise Interrupted("cancelled")
        return f"do_{phase}"

    @listen("do_ingest")
    def ingest(self) -> None:
        run = self._store.load()
        if run.source["kind"] != "prompt":
            self._begin("ingest", role_for("ingest"), "Reading the source")
            self.state.brief = ingest_source(self._store, run, self._context("ingest"))
            self._commit("ingest", "clarify", self.state.brief.summary)
        else:
            self.state.phase = "clarify"

    @listen("do_clarify")
    def clarify(self) -> None:
        self._begin("clarify", role_for("clarify"), "Working out the requirements")
        spec = run_agent(
            self._store, self._context("clarify"), EnvironmentSpec,
            {"request": self.state.request, "source_brief": self.state.brief}, check_spec,
        )  # fmt: skip
        self.state.spec = spec
        if spec.questions:
            self._commit("clarify", "wait_answers", spec.summary, status="awaiting_answers")
        else:
            self._commit("clarify", "plan", spec.summary)

    @listen("do_plan")
    def plan(self) -> None:
        self._begin("plan", role_for("plan"), "Designing the infrastructure")
        plan = run_agent(
            self._store, self._context("plan"), Plan,
            {
                "request": self.state.request,
                "formats": [f.value for f in self.state.formats],
                "specification": self.state.spec,
                "source_brief": self.state.brief,
                "user_answers": self.state.answers,
                "previous_plan": self.state.plan,
                "plan_feedback": self.state.plan_feedback,
            },
            lambda p: check_plan(p, self.state.formats),
        )  # fmt: skip
        self.state.plan = plan
        self._commit("plan", "wait_approval", plan.summary, status="awaiting_approval")

    @listen("do_generate")
    def generate(self) -> None:
        """Writes one format per pass, so a crash loses at most one engineer's work."""
        plan = self._plan()
        fmt = next(f for f in self.state.formats if f not in self.state.generated)
        self._begin("generate", role_for("generate", fmt), f"Writing {fmt.value}")
        planned = {f.path for f in plan.files if f.format == fmt}
        result = run_agent(
            self._store, self._context("generate", fmt), FileSet,
            {"format": fmt.value, "files_to_write": sorted(planned), "plan": plan,
             "specification": self.state.spec, "user_answers": self.state.answers},
            lambda r: check_files(r, planned, require_all=True),
        )  # fmt: skip
        self.state.generated.append(fmt)
        finished = len(self.state.generated) == len(self.state.formats)
        self._commit(
            "generate", "validate" if finished else "generate", result.notes,
            files=[(f.path, fmt, f.content) for f in result.files],
        )  # fmt: skip

    @listen("do_validate")
    def run_validators(self) -> None:
        state = self.state
        self._begin("validate", None, f"Running validators on revision {state.revision}")
        files = self._store.files_at(state.revision)
        report = self._validate(files)
        formatted = [(f.path, files[f.path][0], f.content) for f in report.formatted if f.path in files]
        errors = len(report.errors)

        missing = [t.tool for t in report.tools if t.status == "not_run"]

        # A tool that didn't run found no errors, so compare that first or an outage looks like a fix.
        improved = state.best_errors is None or (len(missing), errors) < (state.best_missing, state.best_errors)
        if improved:
            state.best_missing, state.best_errors, state.best_revision = len(missing), errors, state.revision
        can_repair = errors > 0 and improved and state.repairs < get_settings().max_repairs
        warnings = len(report.findings) - errors
        message = f"{errors} errors, {warnings} warnings"
        if missing:
            message += f". Not run: {', '.join(missing)}"
        if not improved:
            reason = "The repair couldn't be fully checked" if missing else "The repair didn't help"
            message += f". {reason}, so revision {state.best_revision} is kept"
        self._commit("validate", "repair" if can_repair else "review", message, report=report, files=formatted)

    @listen("do_repair")
    def repair(self) -> None:
        """Fixes one revision. Every engineer whose files have errors contributes to it."""
        state = self.state
        current = self._store.files_at(state.revision)
        errors = self._store.report_at(state.revision).errors
        changed: list[tuple[str, Format, str]] = []
        notes: list[str] = []
        for fmt in state.formats:
            files = {path: content for path, (f, content) in current.items() if f == fmt}
            relevant = [e for e in errors if e.file in files]
            if not relevant:
                continue
            self._begin("repair", role_for("repair", fmt), f"Fixing {len(relevant)} errors in {fmt.value}")
            result = run_agent(
                self._store, self._context("repair", fmt), FileSet,
                {"errors": Generated([e.model_dump() for e in relevant]), "files": Generated(files)},
                lambda r, allowed=set(files): check_files(r, allowed, require_all=False),  # type: ignore[misc]
            )  # fmt: skip
            changed += [(f.path, fmt, f.content) for f in result.files if f.content != files[f.path]]
            notes.append(result.notes)
        state.repairs += 1
        if changed:
            state.revision += 1
            self._commit("repair", "validate", " ".join(notes), files=changed)
        else:
            self._commit("repair", "review", "The engineers found nothing they could change.")

    @listen("do_review")
    def review(self) -> None:
        self._begin("review", role_for("review"), "Reviewing security and cost")
        best = self.state.best_revision
        files = {path: content for path, (_, content) in self._store.files_at(best).items()}
        findings = [f.model_dump() for f in self._store.report_at(best).findings]
        self.state.review = run_agent(
            self._store, self._context("review"), Review,
            {"plan": self.state.plan, "files": Generated(files), "validator_findings": Generated(findings)},
        )  # fmt: skip
        self._commit("review", "deliver", self.state.review.summary)

    @listen("do_deliver")
    def deliver(self) -> None:
        clean = self._store.report_at(self.state.best_revision).clean
        verdict = "validated" if clean else "needs_attention"
        message = "Every validator passed" if clean else "Finished with open validator results"
        self._commit("deliver", "done", message, status="completed", verdict=verdict)

    @router(or_(ingest, clarify, plan, generate, run_validators, repair, review, deliver))
    def step_finished(self) -> str:
        return "advance"

    @listen("pause")
    def paused(self) -> None:
        """Nothing left to do until the user acts, or ever."""

    # Helpers

    def _plan(self) -> Plan:
        plan: Plan | None = self.state.plan
        if plan is None:
            raise RuntimeError("generate reached without a plan")
        return plan

    def _context(self, step: str, fmt: Format | None = None) -> CallContext:
        return CallContext(step=step, fmt=fmt, formats=tuple(self.state.formats), revision=self.state.revision)

    def _begin(self, step: str, agent: str | None, message: str) -> None:
        self._store.emit(step, "step_started", {"agent": agent, "message": message})

    def _commit(
        self, step: str, next_phase: str, message: str, *, status: str = "running",
        verdict: str | None = None, files: list[tuple[str, Format, str]] | None = None,
        report: Report | None = None,
    ) -> None:  # fmt: skip
        self.state.phase = next_phase
        payload = {"message": message, "revision": self.state.revision}
        self._store.commit(
            Checkpoint(
                state=self.state,
                step=step,
                events=[("step_completed", payload)],
                files=files or [],
                report=report,
                status=status,
                verdict=verdict,
            )
        )
