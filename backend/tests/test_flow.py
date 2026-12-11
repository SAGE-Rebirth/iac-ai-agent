"""The whole workflow against real Postgres and the real CrewAI Flow, with the scripted model."""

import io
import json
import os
import threading
import uuid
import zipfile
from datetime import timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from app import validation
from app.agent import crews
from app.agent.crews import StepFailed
from app.agent.flow import Validate
from app.agent.schemas import Format, Report
from app.config import get_settings
from app.db.models import Run
from app.db.runs import LeaseLost, RunStore, claim, extend_lease, utcnow
from app.db.session import transaction
from app.llm import factory
from app.llm.demo import DemoLLM
from app.validation import validate_files
from app.worker import execute
from tests.conftest import fake_report, start_run

Files = dict[str, tuple[Format, str]]


def passing(files: Files) -> Report:
    return fake_report(files)


def work(validate: Validate = passing, stopping: threading.Event | None = None) -> None:
    run_id = claim("w1", 60, 3)
    assert run_id
    execute(run_id, "w1", stopping or threading.Event(), validate)


def get(client: TestClient, run_id: str) -> dict:
    return client.get(f"/api/runs/{run_id}").json()


def to_approval(client: TestClient, formats: list[str] | None = None) -> str:
    run_id = start_run(client, formats)
    work()
    assert get(client, run_id)["status"] == "awaiting_answers"
    assert client.post(f"/api/runs/{run_id}/answers", json={"answers": {"retention": "35 days"}}).status_code == 200
    work()
    assert get(client, run_id)["status"] == "awaiting_approval"
    return run_id


def approve(client: TestClient, run_id: str) -> None:
    assert client.post(f"/api/runs/{run_id}/approve", json={"approved": True}).status_code == 200


def steps(client: TestClient, run_id: str, type_: str = "step_completed") -> list[str]:
    with client.stream("GET", f"/api/runs/{run_id}/events") as response:
        lines = [json.loads(x[6:]) for x in response.iter_lines() if x.startswith('data: {"seq')]
    assert [e["seq"] for e in lines] == list(range(1, len(lines) + 1))
    return [e["step"] for e in lines if e["type"] == type_]


def test_full_run_with_repair(client: TestClient) -> None:
    run_id = to_approval(client)
    run = get(client, run_id)
    assert run["files"] == [], "nothing is generated before approval"
    assert run["state"]["answers"]["How long should database backups be kept?"] == "35 days"
    assert "Standby in a second zone" in run["state"]["answers"].values(), "defaults fill unanswered questions"

    approve(client, run_id)
    # The validator rejects the first draft and accepts the repaired one.
    work(lambda files: fake_report(files, errors=int('"biuld"' in str(files) or "biuld" in str(files))))
    run = get(client, run_id)
    assert (run["status"], run["verdict"], run["state"]["best_revision"]) == ("completed", "validated", 1)
    assert [len(r["report"]["findings"]) for r in run["reports"]] == [1, 0]
    expected = ["clarify", "plan", *["generate"] * 4, "validate", "repair", "validate", "review", "deliver"]
    assert steps(client, run_id) == expected

    archive = zipfile.ZipFile(io.BytesIO(client.get(f"/api/runs/{run_id}/export").content))
    assert "VALIDATION.md" in archive.namelist()
    assert b"demo mode" in archive.read("VALIDATION.md")


def test_repairs_stop_when_they_do_not_help(client: TestClient) -> None:
    run_id = to_approval(client, ["terraform"])
    approve(client, run_id)
    work(lambda files: fake_report(files, errors=2))
    run = get(client, run_id)
    assert (run["status"], run["verdict"]) == ("completed", "needs_attention")
    assert (run["state"]["repairs"], run["state"]["best_revision"]) == (1, 0)


def test_a_validator_outage_does_not_count_as_a_repair(client: TestClient) -> None:
    def outage(files: Files) -> Report:
        report = fake_report(files)
        report.tools[0].status = "not_run"
        return report

    run_id = to_approval(client, ["terraform"])
    approve(client, run_id)
    replies = iter([lambda files: fake_report(files, errors=2), outage])
    work(lambda files: next(replies)(files))
    run = get(client, run_id)
    assert len(run["reports"]) == 2
    assert (run["verdict"], run["state"]["best_revision"], run["state"]["best_errors"]) == ("needs_attention", 0, 2)


def test_repairs_are_capped(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    # Each repair changes the file and removes one error, but there are more errors than attempts.
    count = iter(range(100))

    def reply(context: factory.CallContext) -> dict:
        return {"files": [{"path": "kubernetes/api.yaml", "content": f"kind: V{next(count)}"}], "notes": "n"}

    run_id = to_approval(client, ["kubernetes"])
    approve(client, run_id)
    original = factory.make_llm

    def make(context: factory.CallContext) -> DemoLLM:
        llm = original(context)
        if context.step == "repair":
            llm._reply = json.dumps(reply(context))
        return llm

    monkeypatch.setattr(crews, "make_llm", make)
    remaining = iter([9, 8, 7, 6, 5])
    work(lambda files: fake_report(files, errors=next(remaining)))
    run = get(client, run_id)
    assert run["state"]["repairs"] == get_settings().max_repairs == 3
    assert (run["verdict"], run["state"]["best_revision"], run["state"]["best_errors"]) == ("needs_attention", 3, 6)


def test_crash_resumes_without_repeating_finished_steps(client: TestClient) -> None:
    run_id = to_approval(client, ["terraform", "kubernetes"])
    approve(client, run_id)

    class Killed(BaseException):
        """Like a killed process: no handler in the worker gets to tidy up."""

    def die(_files: Files) -> Report:
        raise Killed

    claimed = claim("dead", 60, 3)
    assert claimed
    with pytest.raises(Killed):
        execute(claimed, "dead", threading.Event(), die)
    assert claim("w2", 60, 3) is None, "the lease still protects the run"
    with transaction() as db:
        db.get_one(Run, claimed).lease_until = utcnow() - timedelta(seconds=1)
    work()
    assert get(client, run_id)["verdict"] == "validated"
    assert steps(client, run_id).count("generate") == 2, "one per format, not repeated"
    with pytest.raises(LeaseLost):
        RunStore(claimed, "dead").emit("validate", "late", {})


def test_gives_up_after_repeated_crashes(client: TestClient) -> None:
    run_id = start_run(client)
    for _ in range(3):
        claim("dead", -1, 3)
    assert claim("w", 60, 3) is None
    run = get(client, run_id)
    assert run["status"] == "failed"
    assert "stopped" in run["error"]


def test_two_workers_never_share_a_run(client: TestClient) -> None:
    ids = {start_run(client) for _ in range(4)}
    claimed: list[uuid.UUID | None] = []
    threads = [threading.Thread(target=lambda n=n: claimed.append(claim(f"w{n}", 60, 3))) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    got = [str(c) for c in claimed if c]
    assert len(got) == len(set(got))
    assert set(got) <= ids
    assert extend_lease(uuid.UUID(got[0]), "someone-else", 60) is False


def test_cancel_running_and_waiting(client: TestClient) -> None:
    waiting = to_approval(client)
    assert client.post(f"/api/runs/{waiting}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/runs/{waiting}/approve", json={"approved": True}).status_code == 409

    running = start_run(client)
    claimed = claim("w1", 60, 3)
    assert claimed
    client.post(f"/api/runs/{running}/cancel")
    execute(claimed, "w1", threading.Event(), passing)
    assert get(client, running)["status"] == "cancelled"


@pytest.mark.parametrize("step", ["clarify", "plan"])
def test_cancel_during_the_step_before_a_pause(client: TestClient, monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    original = factory.make_llm

    def cancel_first(context: factory.CallContext) -> DemoLLM:
        if context.step == step:
            assert client.post(f"/api/runs/{run_id}/cancel").json()["status"] == "running"
        return original(context)

    run_id = start_run(client, ["terraform"])
    if step == "plan":
        work()
        client.post(f"/api/runs/{run_id}/answers", json={"answers": {}})
    monkeypatch.setattr(crews, "make_llm", cancel_first)
    work()
    assert get(client, run_id)["status"] == "cancelled"
    assert steps(client, run_id, "run_cancelled") == [step]


def test_cancel_wins_over_a_failing_step(client: TestClient) -> None:
    run_id = to_approval(client, ["terraform"])
    approve(client, run_id)

    def cancel_then_fail(_files: Files) -> Report:
        client.post(f"/api/runs/{run_id}/cancel")
        raise StepFailed("broken")

    work(cancel_then_fail)
    run = get(client, run_id)
    assert (run["status"], run["error"]) == ("cancelled", None)


def test_retry_forgets_an_old_cancel(client: TestClient) -> None:
    run_id = start_run(client)
    with transaction() as db:
        run = db.get_one(Run, uuid.UUID(run_id))
        run.status, run.cancel_requested = "failed", True
    assert client.post(f"/api/runs/{run_id}/retry").status_code == 200
    work()
    assert get(client, run_id)["status"] == "awaiting_answers"


def test_runs_never_continue_in_the_other_mode(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    approving = to_approval(client)
    answering = start_run(client)
    work()
    queued = start_run(client)
    monkeypatch.setattr(get_settings(), "llm_mode", "live")
    assert client.post(f"/api/runs/{answering}/answers", json={"answers": {}}).status_code == 409
    assert client.post(f"/api/runs/{approving}/approve", json={"approved": True}).status_code == 409
    work()
    run = get(client, queued)
    assert run["status"] == "failed"
    assert "demo and live" in run["error"]
    assert run["tokens"] == 0
    assert client.post(f"/api/runs/{queued}/retry").status_code == 409


def test_shutdown_requeues(client: TestClient) -> None:
    run_id = start_run(client)
    stopping = threading.Event()
    stopping.set()
    work(stopping=stopping)
    assert get(client, run_id)["status"] == "queued"


def test_failure_is_visible_and_retryable(client: TestClient) -> None:
    run_id = to_approval(client, ["terraform"])
    approve(client, run_id)

    def fail(_files: Files) -> Report:
        raise StepFailed("Told to the user")

    work(fail)
    run = get(client, run_id)
    assert (run["status"], run["error"], run["state"]["phase"]) == ("failed", "Told to the user", "validate")
    assert client.post(f"/api/runs/{run_id}/retry").status_code == 200
    work()
    assert get(client, run_id)["verdict"] == "validated"


def test_unusable_model_output_fails_after_one_retry(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    class Bad(DemoLLM):
        def call(self, *args: object, **kwargs: object) -> str:
            calls.append(1)
            plan = json.loads(super().call())
            plan["files"][0]["path"] = "terraform/../../etc/passwd"
            return json.dumps(plan)

    original = factory.make_llm
    run_id = start_run(client, ["terraform"])
    work()
    client.post(f"/api/runs/{run_id}/answers", json={"answers": {}})
    monkeypatch.setattr(crews, "make_llm", lambda c: Bad.for_call(c, 0) if c.step == "plan" else original(c))
    work()
    run = get(client, run_id)
    assert run["status"] == "failed"
    assert "failed its checks twice" in run["error"]
    assert len(calls) == 2


def test_transient_model_errors_are_retried(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    failures = iter([True, True, False])

    class Flaky(DemoLLM):
        def call(self, *args: object, **kwargs: object) -> str:
            if next(failures, False):
                raise httpx.ReadTimeout("slow")
            return super().call()

    monkeypatch.setattr(crews, "make_llm", lambda c: Flaky.for_call(c, 0))
    monkeypatch.setattr(crews.time, "sleep", lambda _s: None)
    run_id = start_run(client)
    work()
    assert get(client, run_id)["status"] == "awaiting_answers"


def test_token_budget_stops_the_run(client: TestClient) -> None:
    run_id = start_run(client)
    with transaction() as db:
        db.get_one(Run, uuid.UUID(run_id)).tokens = get_settings().run_token_budget
    work()
    assert "limit of 400,000 tokens" in get(client, run_id)["error"]


def test_unreachable_validator_is_never_a_pass(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise httpx.ConnectError("down")

    monkeypatch.setattr(validation.httpx, "post", refuse)
    run_id = to_approval(client, ["terraform"])
    approve(client, run_id)
    work(validate_files)
    run = get(client, run_id)
    assert run["verdict"] == "needs_attention"
    assert {t["status"] for t in run["reports"][0]["report"]["tools"]} == {"not_run"}


@pytest.mark.validators
def test_demo_scenario_against_real_validators(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    url = os.environ.get("TEST_VALIDATOR_URL")
    if not url:
        pytest.skip("TEST_VALIDATOR_URL not set")
    monkeypatch.setattr(get_settings(), "validator_url", url)
    run_id = to_approval(client)
    approve(client, run_id)
    work(validate_files)
    run = get(client, run_id)
    first, second = (Report.model_validate(r["report"]) for r in run["reports"])
    assert {f.tool for f in first.errors} == {"tofu validate", "checkov", "cfn-lint", "kubeconform", "actionlint"}
    assert second.clean
    assert run["verdict"] == "validated"
