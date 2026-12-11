"""Worker process. Runs one job at a time; add processes to scale out."""

import os
import signal
import socket
import threading
import uuid
from types import FrameType

import structlog

from app.agent.crews import StepFailed
from app.agent.flow import GroundplanFlow, Interrupted, Validate
from app.config import get_settings
from app.db.runs import MODE_CHANGED, LeaseLost, RunStore, claim, extend_lease
from app.logging import configure_logging
from app.sources.repo import SourceError
from app.validation import validate_files

log = structlog.get_logger()


def _heartbeat(run_id: uuid.UUID, owner: str, lease_seconds: int, done: threading.Event) -> None:
    while not done.wait(lease_seconds / 4):
        try:
            if not extend_lease(run_id, owner, lease_seconds):
                return
        except Exception:
            # A missed beat is survivable: the lease spans four, and writes are fenced by it.
            log.exception("heartbeat_failed", run_id=str(run_id))


def execute(run_id: uuid.UUID, owner: str, stopping: threading.Event, validate: Validate = validate_files) -> None:
    store = RunStore(run_id, owner)
    done = threading.Event()
    lease = get_settings().lease_seconds
    threading.Thread(target=_heartbeat, args=(run_id, owner, lease, done), daemon=True).start()
    phase = "ingest"
    with structlog.contextvars.bound_contextvars(run_id=str(run_id)):
        try:
            run = store.load()
            phase = run.state["phase"]
            if run.llm_mode != get_settings().effective_llm_mode:
                raise StepFailed(MODE_CHANGED)
            flow = GroundplanFlow(store, validate, stopping.is_set)
            try:
                flow.kickoff(inputs=run.state)
            finally:
                phase = flow.state.phase
            log.info("run_paused_or_finished", phase=phase)
        except LeaseLost:
            log.warning("lease_lost")
        except Interrupted as exc:
            if exc.reason == "cancelled":
                store.finish(phase, "cancelled", "run_cancelled", "Cancelled")
            else:
                store.finish(phase, "queued", "run_requeued", "Worker restarting; the run will continue shortly")
        except (StepFailed, SourceError) as exc:
            log.warning("run_failed", phase=phase, error=str(exc))
            store.finish(phase, "failed", "run_failed", str(exc))
        except Exception:
            log.exception("run_crashed", phase=phase)
            store.finish(phase, "failed", "run_failed", "Something went wrong in this step. Retry it.")
        finally:
            done.set()


def main() -> None:
    configure_logging()
    settings = get_settings()
    owner = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
    stopping = threading.Event()

    def stop(_signal: int, _frame: FrameType | None) -> None:
        stopping.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info("worker_started", owner=owner, llm_mode=settings.effective_llm_mode)
    while not stopping.is_set():
        try:
            run_id = claim(owner, settings.lease_seconds, settings.max_run_attempts)
            if run_id:
                execute(run_id, owner, stopping)
                continue
        except Exception:
            log.exception("worker_loop_error")  # e.g. the database restarting; keep polling
        stopping.wait(settings.worker_poll_seconds)
    log.info("worker_stopped")


if __name__ == "__main__":
    main()
