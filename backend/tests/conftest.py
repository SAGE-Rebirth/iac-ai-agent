import os
import uuid
from collections.abc import Iterator

from cryptography.fernet import Fernet

# Set before the app is imported. A developer's real key must never be used by tests.
os.environ.update(
    DATABASE_URL=os.environ.get(
        "TEST_DATABASE_URL", "postgresql+psycopg://groundplan:groundplan@localhost:55432/groundplan_test"
    ),
    ENCRYPTION_KEY=Fernet.generate_key().decode(),
    GEMINI_API_KEY="",
    LLM_MODE="demo",
    DEMO_DELAY_SECONDS="0",
    COOKIE_SECURE="false",
    ENVIRONMENT="development",
    CREWAI_DISABLE_TELEMETRY="true",
    CREWAI_TRACING_ENABLED="false",
)

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.agent.schemas import Finding, Format, Report, ToolResult
from app.db.models import Base
from app.db.session import engine
from app.main import app

HEADERS = {"X-Groundplan": "1"}


@pytest.fixture(scope="session", autouse=True)
def _schema() -> None:
    assert engine().url.database.endswith("_test"), "tests erase their database"
    command.upgrade(Config("alembic.ini"), "head")


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    yield
    with engine().begin() as db:
        db.execute(text(f"TRUNCATE {', '.join(t.name for t in Base.metadata.sorted_tables)} CASCADE"))


def new_client() -> TestClient:
    client = TestClient(app, headers=HEADERS)
    body = {"email": f"{uuid.uuid4().hex[:8]}@example.com", "password": "correct-horse-battery"}
    assert client.post("/api/auth/register", json=body).status_code == 201
    return client


@pytest.fixture
def client() -> TestClient:
    return new_client()


ALL = [f.value for f in Format]


def start_run(client: TestClient, formats: list[str] | None = None) -> str:
    body = {"request": "An API with a database", "formats": formats or ALL, "source": {"kind": "prompt"}}
    response = client.post("/api/runs", json=body)
    assert response.status_code == 201, response.text
    return response.json()["id"]


def fake_report(files: dict[str, tuple[Format, str]], errors: int = 0) -> Report:
    path, (fmt, _) = next(iter(files.items()))
    finding = Finding(tool="fake", rule="X1", severity="error", message="broken", file=path, line=1)
    return Report(
        tools=[ToolResult(tool="fake", format=fmt, status="failed" if errors else "passed")],
        findings=[finding] * errors,
    )
