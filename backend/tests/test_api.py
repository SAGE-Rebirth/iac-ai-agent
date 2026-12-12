import json
import uuid
from datetime import timedelta

import boto3
import httpx
import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient
from moto import mock_aws
from sqlalchemy import delete, select

from app import accounts
from app.config import get_settings
from app.db.models import Connection, Run, RunEvent, UserSession, Workspace
from app.db.runs import append_event, utcnow
from app.db.session import transaction
from app.delivery.github import DeliveryError, blob_sha, open_pull_request
from app.main import app
from app.sources import aws
from app.sources.aws import assume_role, scan
from app.sources.repo import SourceError
from tests.conftest import HEADERS, new_client, start_run

TOKEN = "github_pat_" + "x" * 40


def test_sign_in_flow() -> None:
    client = TestClient(app, headers=HEADERS)
    creds = {"email": "Dev@Example.com", "password": "correct-horse-battery"}
    response = client.post("/api/auth/register", json=creds)
    assert response.status_code == 201
    assert "httponly" in response.headers["set-cookie"].lower()
    assert client.post("/api/auth/register", json=creds).status_code == 409
    assert client.get("/api/auth/me").json()["email"] == "dev@example.com"
    old = client.cookies["groundplan_session"]
    assert client.post("/api/auth/logout").status_code == 204
    client.cookies.set("groundplan_session", old)
    assert client.get("/api/auth/me").status_code == 401, "signing out revokes the session on the server"
    client.cookies.clear()
    assert client.post("/api/auth/login", json={**creds, "password": "wrong-password"}).status_code == 401
    assert client.post("/api/auth/login", json=creds).status_code == 200


def test_login_is_rate_limited() -> None:
    client = TestClient(app, headers=HEADERS)
    creds = {"email": "nobody@example.com", "password": "wrong-password"}
    codes = [client.post("/api/auth/login", json=creds).status_code for _ in range(11)]
    assert codes == [401] * 10 + [429]


def test_accounts_can_be_created_when_signup_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "allow_signup", False)
    client = TestClient(app, headers=HEADERS)
    creds = {"email": "admin@example.com", "password": "correct-horse-battery"}
    assert client.post("/api/auth/register", json=creds).status_code == 403
    monkeypatch.setattr("app.accounts.getpass", lambda _prompt: creds["password"])
    assert accounts.main(["accounts", "Admin@Example.com"]) == 0
    assert client.post("/api/auth/login", json=creds).status_code == 200


def test_csrf(client: TestClient) -> None:
    assert client.post("/api/auth/logout", headers={"X-Groundplan": ""}).status_code == 403
    assert client.post("/api/auth/logout", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/auth/logout", headers={"Origin": "http://localhost:8080"}).status_code == 204


def test_validation_errors_never_echo_input() -> None:
    client = TestClient(app, headers=HEADERS)
    response = client.post("/api/auth/register", json={"email": "a@example.com", "password": "tiny-pw"})
    assert response.status_code == 422
    assert "tiny-pw" not in response.text


def test_every_route_needs_a_session() -> None:
    client = TestClient(app, headers=HEADERS)
    public = {"/api/auth/register", "/api/auth/login", "/api/auth/logout", "/api/meta"}
    checked = 0
    for path, methods in app.openapi()["paths"].items():
        if not path.startswith("/api") or path in public:
            continue
        for method in methods:
            url = path.replace("{run_id}", str(uuid.uuid4())).replace("{connection_id}", str(uuid.uuid4()))
            assert client.request(method, url, json={}).status_code == 401, f"{method} {path}"
            checked += 1
    assert checked >= 15


def test_workspaces_are_isolated(client: TestClient) -> None:
    run_id = start_run(client)
    connection = client.post("/api/connections", json={"kind": "github", "name": "gh", "token": TOKEN}).json()["id"]
    other = new_client()
    assert other.get("/api/runs").json() == []
    assert other.get("/api/connections").json() == []
    calls = [
        ("GET", "", None), ("DELETE", "", None), ("GET", "/events", None), ("GET", "/export", None),
        ("POST", "/answers", {"answers": {}}), ("POST", "/approve", {"approved": True}), ("POST", "/cancel", None),
        ("POST", "/retry", None),
        ("POST", "/pull-request", {"repo_url": "https://github.com/a/b", "connection_id": connection}),
    ]  # fmt: skip
    for method, suffix, body in calls:
        assert other.request(method, f"/api/runs/{run_id}{suffix}", json=body).status_code == 404, suffix
    assert other.delete(f"/api/connections/{connection}").status_code == 404


def test_connection_secrets_are_write_only(client: TestClient) -> None:
    created = client.post("/api/connections", json={"kind": "github", "name": "gh", "token": TOKEN})
    assert TOKEN not in created.text + client.get("/api/connections").text
    with transaction() as db:
        stored = db.scalars(select(Connection)).one().encrypted_secret
    assert stored
    assert TOKEN not in stored


def test_connections_are_limited(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.api import connections

    monkeypatch.setattr(connections, "MAX_CONNECTIONS", 2)
    body = {"kind": "aws", "name": "x", "region": "us-east-1"}
    assert [client.post("/api/connections", json=body).status_code for _ in range(3)] == [201, 201, 409]


def test_run_quota(client: TestClient) -> None:
    with transaction() as db:
        db.scalars(select(Workspace)).one().monthly_runs = 1
    start_run(client)
    body = {"request": "Another environment", "formats": ["terraform"], "source": {"kind": "prompt"}}
    assert client.post("/api/runs", json=body).status_code == 402
    usage = client.get("/api/usage").json()
    assert (usage["runs"], usage["runs_limit"]) == (1, 1)


def test_demo_mode_is_honest(client: TestClient) -> None:
    meta = client.get("/api/meta").json()
    assert meta["llm_mode"] == "demo"
    run = client.get(f"/api/runs/{start_run(client)}").json()
    assert run["request"] == meta["demo_request"], "the stored request is the one being answered"
    repo = {"kind": "repo", "url": "https://github.com/a/b"}
    body = {"request": "Deploy this repository", "formats": ["terraform"], "source": repo}
    assert client.post("/api/runs", json=body).status_code == 409


def test_live_mode_redacts_requests_and_checks_sources(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "llm_mode", "live")
    body = {"request": "Use DB_PASSWORD=hunter2hunter2 please", "formats": ["terraform"], "source": {"kind": "prompt"}}
    run_id = client.post("/api/runs", json=body).json()["id"]
    assert "hunter2" not in client.get(f"/api/runs/{run_id}").text
    body["source"] = {"kind": "repo", "url": "https://evil.example/a/b"}
    assert client.post("/api/runs", json=body).status_code == 422
    body["source"] = {"kind": "aws", "connection_id": str(uuid.uuid4())}
    assert client.post("/api/runs", json=body).status_code == 404


def test_blank_requests_are_rejected(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "llm_mode", "live")
    body = {"request": " \n" * 20, "formats": ["terraform"], "source": {"kind": "prompt"}}
    assert client.post("/api/runs", json=body).status_code == 422


def test_events_replay_after_last_seen(client: TestClient) -> None:
    run_id = start_run(client)
    with transaction() as db:
        run = db.get_one(Run, uuid.UUID(run_id), with_for_update=True)
        for n in range(250):  # more than one batch
            append_event(db, run, "plan", "note", {"n": n})
        run.status = "cancelled"
    with client.stream("GET", f"/api/runs/{run_id}/events", headers={"Last-Event-ID": "100"}) as response:
        ids = [int(line[4:]) for line in response.iter_lines() if line.startswith("id: ")]
    assert ids == list(range(101, 252))


def test_stream_stops_after_sign_out(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run waiting on the user never finishes, so the stream itself must notice the session is gone."""
    from app.api import runs as runs_api

    monkeypatch.setattr(runs_api, "RECHECK_SECONDS", 0)
    monkeypatch.setattr(runs_api, "POLL_SECONDS", 0.01)
    run_id = start_run(client)
    with client.stream("GET", f"/api/runs/{run_id}/events") as response:
        assert response.status_code == 200
        with transaction() as db:
            db.execute(delete(UserSession))
        lines = list(response.iter_lines())
    assert "event: end" in lines


def test_stream_has_a_lifetime(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """It closes without "end", so the browser reconnects and the sign-in is checked again."""
    from app.api import runs as runs_api

    monkeypatch.setattr(runs_api, "STREAM_SECONDS", 0)
    run_id = start_run(client)
    with client.stream("GET", f"/api/runs/{run_id}/events") as response:
        lines = list(response.iter_lines())
    assert "event: end" not in lines


@pytest.mark.parametrize(
    ("status", "action", "body"),
    [("awaiting_approval", "approve", {"approved": True}), ("failed", "retry", None)],
)
def test_runs_from_an_earlier_month_cant_continue(
    client: TestClient, status: str, action: str, body: dict | None
) -> None:
    """Their tokens count toward a month that has ended, which would get around this month's allowance."""
    run_id = start_run(client)
    with transaction() as db:
        run = db.get_one(Run, uuid.UUID(run_id))
        run.status, run.created_at = status, utcnow() - timedelta(days=40)
    response = client.post(f"/api/runs/{run_id}/{action}", json=body)
    assert response.status_code == 409
    assert "earlier month" in response.json()["detail"]


def test_delete_old_run(client: TestClient) -> None:
    run_id = start_run(client)
    assert client.delete(f"/api/runs/{run_id}").status_code == 409
    with transaction() as db:
        run = db.get_one(Run, uuid.UUID(run_id))
        run.status, run.created_at = "completed", utcnow() - timedelta(days=40)
    assert client.delete(f"/api/runs/{run_id}").status_code == 204
    with transaction() as db:
        assert db.scalars(select(RunEvent)).all() == []


@mock_aws
def test_aws_connection(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "testing")
    created = client.post("/api/connections", json={"kind": "aws", "name": "prod", "region": "us-east-1"}).json()
    monkeypatch.setattr(aws, "requires_external_id", lambda _sts, _arn: True)  # moto doesn't check it
    base = f"/api/connections/{created['id']}"
    assert created["config"]["external_id"] in client.get(f"{base}/role-template").text
    assert client.post(f"{base}/test").status_code == 409
    assert client.put(f"{base}/role", json={"role_arn": "nope"}).status_code == 422
    assert client.put(f"{base}/role", json={"role_arn": "arn:aws:iam::123456789012:role/scan"}).status_code == 200
    boto3.client("sqs", region_name="us-east-1").create_queue(QueueName="orders")
    result = client.post(f"{base}/test").json()
    assert result["counts"]["queues"] == 1
    assert result["counts"]["vpcs"] == 1


@mock_aws
def test_aws_scan_survives_denied_services(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "testing")
    monkeypatch.setattr(aws, "requires_external_id", lambda _sts, _arn: True)
    session = assume_role("arn:aws:iam::123456789012:role/scan", "external", "us-east-1")
    original = session.client

    def deny_rds(service: str, **kwargs: object) -> object:
        if service == "rds":
            raise boto3.client("s3").exceptions.ClientError({"Error": {"Code": "AccessDenied"}}, "Describe")
        return original(service, **kwargs)

    monkeypatch.setattr(session, "client", deny_rds)
    inventory = scan(session, "us-east-1")
    assert inventory.gaps == ["databases: AccessDenied"]
    assert "vpcs" in inventory.resources


@mock_aws
def test_aws_refuses_roles_that_ignore_the_external_id(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, "testing")
    with pytest.raises(SourceError, match="external ID"):  # moto accepts any external ID
        assume_role("arn:aws:iam::123456789012:role/scan", "external", "us-east-1")

    class Sts:
        code = "AccessDenied"

        def assume_role(self, **_kwargs: str) -> None:
            raise ClientError({"Error": {"Code": self.code}}, "AssumeRole")

    sts = Sts()
    assert aws.requires_external_id(sts, "arn")
    sts.code = "ExpiredToken"  # proves nothing about the role
    with pytest.raises(ClientError):
        aws.requires_external_id(sts, "arn")


@pytest.mark.parametrize("open_pulls", [[], [{"html_url": "https://github.com/pr/7"}]])
def test_pull_request_can_be_retried(open_pulls: list[dict]) -> None:
    """The first try created the branch, then GitHub refused the pull request."""
    refs: set[str] = set()
    allowed = False

    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/repos/acme/infra")
        assert request.method in ("GET", "POST"), "an existing branch is never rewritten"
        if path == "/git/refs":
            ref = json.loads(request.content)["ref"]
            if ref in refs:
                return httpx.Response(422, json={"message": "Reference already exists"})
            refs.add(ref)
        if path == "/compare/main...groundplan/1":
            return httpx.Response(200, json={"files": [{"filename": "a", "status": "added", "sha": blob_sha("x")}]})
        if path == "/pulls":
            if request.method == "GET":
                assert request.url.params["head"] == "acme:groundplan/1"
                return httpx.Response(200, json=open_pulls)
            return httpx.Response(201, json={"html_url": "https://github.com/pr/1"}) if allowed else httpx.Response(403)
        return httpx.Response(200, json={
            "default_branch": "main", "object": {"sha": "s"}, "tree": {"sha": "s"}, "sha": "s",
        })  # fmt: skip

    def attempt() -> str:
        http = httpx.Client(transport=httpx.MockTransport(github))
        return open_pull_request("https://github.com/acme/infra", TOKEN, "groundplan/1", "t", "b", {"a": "x"}, http)

    with pytest.raises(DeliveryError, match="refused"):
        attempt()
    allowed = True
    assert attempt() == (open_pulls[0]["html_url"] if open_pulls else "https://github.com/pr/1")


@pytest.mark.parametrize(
    "listed",
    [
        [{"filename": "a", "status": "added", "sha": blob_sha("tampered")}],
        [{"filename": "a", "status": "added", "sha": blob_sha("x")},
         {"filename": ".github/workflows/steal.yml", "status": "added", "sha": blob_sha("y")}],
        [{"filename": "a", "status": "renamed", "sha": blob_sha("x"), "previous_filename": "guard.yml"}],
        [],
    ],
)  # fmt: skip
def test_pull_request_refuses_an_existing_branch_with_other_content(listed: list[dict]) -> None:
    """Someone else made the branch first. The report must not vouch for files it never checked."""
    posted: list[str] = []

    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/repos/acme/infra")
        if request.method == "POST":
            posted.append(path)
        if path == "/git/refs":
            return httpx.Response(422, json={"message": "Reference already exists"})
        if path.startswith("/compare/"):
            return httpx.Response(200, json={"files": listed})
        return httpx.Response(200, json={"default_branch": "main", "object": {"sha": "s"}, "tree": {"sha": "s"},
                                         "sha": "s", "html_url": "https://github.com/pr/1"})  # fmt: skip

    http = httpx.Client(transport=httpx.MockTransport(github))
    with pytest.raises(DeliveryError, match="already exists with different files"):
        open_pull_request("https://github.com/acme/infra", TOKEN, "groundplan/1", "t", "b", {"a": "x"}, http)
    assert "/pulls" not in posted


def test_blob_sha_matches_git() -> None:
    assert blob_sha("hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"  # git hash-object


def test_pull_request() -> None:
    seen: list[tuple[str, str, dict]] = []

    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/repos/acme/infra")
        seen.append((request.method, path, json.loads(request.content or b"{}")))
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        replies = {
            "": {"default_branch": "trunk"}, "/git/ref/heads/trunk": {"object": {"sha": "head"}},
            "/git/commits/head": {"tree": {"sha": "tree"}}, "/git/trees": {"sha": "new-tree"},
            "/git/commits": {"sha": "commit"}, "/git/refs": {}, "/pulls": {"html_url": "https://github.com/pr/1"},
        }  # fmt: skip
        return httpx.Response(200, json=replies[path])

    client = httpx.Client(transport=httpx.MockTransport(github))
    files = {"terraform/a.tf": "x"}
    url = open_pull_request("https://github.com/acme/infra", TOKEN, "groundplan/1", "t", "b", files, client)
    assert url == "https://github.com/pr/1"
    assert seen[-2][2] == {"ref": "refs/heads/groundplan/1", "sha": "commit"}, "only a new branch is written"
    assert seen[-1][2]["base"] == "trunk"

    denied = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(403)))
    with pytest.raises(DeliveryError, match="refused"):
        open_pull_request("https://github.com/acme/infra", TOKEN, "b", "t", "b", files, denied)


def test_health_and_metrics(client: TestClient) -> None:
    start_run(client)
    assert client.get("/healthz").json() == {"status": "ok"}
    assert 'runs{status="queued"} 1.0' in client.get("/metrics").text
