"""Live mode through the real Gemini SDK, talking to a local stand-in for Google's API."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.agent.schemas import Format
from app.config import get_settings
from app.llm.demo import scripted_reply
from app.llm.factory import CallContext
from app.sources import ingest
from app.sources.repo import Snapshot
from tests.test_flow import get, work


class FakeGemini:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.replies: list[dict | int] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if self.path.endswith(":countTokens"):
                    return self.send(200, {"totalTokens": 10})
                fake.requests.append({"path": self.path, "key": self.headers.get("x-goog-api-key"), "body": body})
                reply = fake.replies.pop(0) if fake.replies else 500
                status = reply if isinstance(reply, int) else 200
                error = {"error": {"code": status, "message": "busy", "status": "UNAVAILABLE"}}
                self.send(status, error if isinstance(reply, int) else reply)

            def send(self, status: int, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args: object) -> None: ...

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def reply(part: dict) -> dict:
    return {
        "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP", "index": 0}],
        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 50, "totalTokenCount": 150},
    }


@pytest.fixture
def gemini(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeGemini]:
    fake = FakeGemini()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{fake.server.server_port}")
    monkeypatch.setattr(get_settings(), "llm_mode", "live")
    monkeypatch.setattr(get_settings(), "gemini_api_key", SecretStr("test-key"))
    monkeypatch.setattr("app.agent.crews.time.sleep", lambda _s: None)
    yield fake
    fake.server.shutdown()


SPEC = reply({"text": json.dumps(scripted_reply(CallContext("clarify", tuple(Format))))})


def start(client: TestClient, source: dict) -> str:
    body = {"request": "Run this in production", "formats": ["terraform"], "source": source}
    response = client.post("/api/runs", json=body)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_structured_output_and_token_accounting(client: TestClient, gemini: FakeGemini) -> None:
    gemini.replies = [SPEC]
    run_id = start(client, {"kind": "prompt"})
    work()
    run = get(client, run_id)
    assert run["status"] == "awaiting_answers", run["error"]
    assert (run["tokens"], run["llm_calls"]) == (150, 1)
    sent = gemini.requests[0]
    assert sent["key"] == "test-key"
    assert "gemini-3.8-flash:generateContent" in sent["path"]
    config = sent["body"]["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert "questions" in json.dumps(config)


def test_recovers_from_server_errors(client: TestClient, gemini: FakeGemini) -> None:
    gemini.replies = [503, 503, SPEC]
    run_id = start(client, {"kind": "prompt"})
    work()
    assert get(client, run_id)["status"] == "awaiting_answers"


def test_rejected_key_is_explained_and_not_retried(client: TestClient, gemini: FakeGemini) -> None:
    gemini.replies = [403, SPEC]
    run_id = start(client, {"kind": "prompt"})
    work()
    run = get(client, run_id)
    assert run["status"] == "failed"
    assert "API key" in run["error"]
    assert len(gemini.requests) == 1


def test_analyst_reads_repo_files_with_tools(
    client: TestClient, gemini: FakeGemini, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = Snapshot("acme/shop", {"Dockerfile": "EXPOSE 3000"}, ["Dockerfile"], False)
    monkeypatch.setattr(ingest, "fetch_repo", lambda _url, _token: snapshot)
    brief = {"summary": "A web app", "runtime": "Node", "needs": ["port 3000"], "evidence": ["Dockerfile"]}
    call = {"functionCall": {"name": "read_file", "args": {"path": "Dockerfile"}}}
    # The spare brief covers CrewAI's optional extra request to convert the answer to the schema.
    gemini.replies = [reply(call), reply({"text": json.dumps(brief)}), reply({"text": json.dumps(brief)})]
    run_id = start(client, {"kind": "repo", "url": "https://github.com/acme/shop"})
    work()
    run = get(client, run_id)
    assert run["state"]["brief"] == brief
    assert "EXPOSE 3000" in json.dumps(gemini.requests[1]["body"]), "the tool result went back to the model"
    client.post(f"/api/runs/{run_id}/cancel")
    with client.stream("GET", f"/api/runs/{run_id}/events") as response:
        text = "".join(response.iter_text())
    assert '"tool": "read_file"' in text
