"""Turns a run's source into a brief written by the Source Analyst."""

import uuid

from app.agent.crews import run_agent
from app.agent.schemas import SourceBrief
from app.db.models import Connection, Run
from app.db.runs import RunStore
from app.db.session import transaction
from app.llm.factory import CallContext
from app.security import decrypt
from app.sources.aws import assume_role, scan
from app.sources.repo import SourceError, fetch_repo, repo_tools


def load_connection(run: Run, kind: str) -> Connection:
    with transaction() as db:
        connection = db.get(Connection, uuid.UUID(run.source["connection_id"]))
        if connection is None or connection.workspace_id != run.workspace_id or connection.kind != kind:
            raise SourceError("The connection this run used has been removed.")
        return connection


def ingest_source(store: RunStore, run: Run, context: CallContext) -> SourceBrief:
    request = run.state["request"]
    if run.source["kind"] == "repo":
        token = None
        if run.source.get("connection_id"):
            token = decrypt(load_connection(run, "github").encrypted_secret or "")
        snapshot = fetch_repo(run.source["url"], token)
        note = " (partial: size limit reached)" if snapshot.truncated else ""
        store.emit("ingest", "evidence", {"message": f"Read {len(snapshot.files)} files from {snapshot.name}{note}"})
        sections = {"request": request, "repository": snapshot.name, "files": "\n".join(snapshot.listing[:2000])}
        return run_agent(store, context, SourceBrief, sections, tools=repo_tools(snapshot))

    connection = load_connection(run, "aws")
    region = connection.config["region"]
    session = assume_role(connection.config["role_arn"], connection.config["external_id"], region)
    inventory = scan(session, region)
    count = sum(len(v) for v in inventory.resources.values())
    store.emit("ingest", "evidence", {"message": f"Found {count} resources in {region}", "gaps": inventory.gaps})
    sections = {"request": request, "region": region, "inventory": inventory.resources, "not_readable": inventory.gaps}
    return run_agent(store, context, SourceBrief, sections)
