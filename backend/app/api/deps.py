"""Request dependencies: database session, CSRF check, rate limits and the signed-in principal."""

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated

from fastapi import Cookie, Depends, HTTPException, Request
from sqlalchemy import case, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Connection, Membership, RateLimit, Run, User, UserSession, Workspace
from app.db.runs import utcnow
from app.db.session import transaction
from app.security import token_digest

COOKIE = "groundplan_session"


def get_db() -> Iterator[Session]:
    with transaction() as db:
        yield db


# "function" scope commits before the response is sent, so a client never sees a success that
# failed to commit, or reads stale data straight after a write.
Db = Annotated[Session, Depends(get_db, scope="function")]


@dataclass(frozen=True)
class Principal:
    user: User
    workspace: Workspace


def current_principal(db: Db, groundplan_session: Annotated[str | None, Cookie()] = None) -> Principal:
    row = None
    if groundplan_session:
        row = db.execute(
            select(User, Workspace)
            .join(UserSession, UserSession.user_id == User.id)
            .join(Membership, Membership.user_id == User.id)
            .join(Workspace, Workspace.id == Membership.workspace_id)
            .where(UserSession.token_digest == token_digest(groundplan_session))
            .where(UserSession.expires_at > func.now())
            .order_by(Workspace.created_at)
            .limit(1)
        ).first()
    if row is None:
        raise HTTPException(401, "Sign in to continue.")
    return Principal(row[0], row[1])


Me = Annotated[Principal, Depends(current_principal)]


def check_origin(request: Request) -> None:
    """CSRF defence on top of SameSite cookies: writes need our header and a known origin."""
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    origin = request.headers.get("origin")
    if request.headers.get("x-groundplan") != "1" or (origin and origin not in get_settings().origins):
        raise HTTPException(403, "This request didn't come from an allowed origin.")


def client_ip(request: Request) -> str:
    if get_settings().trust_proxy and (real := request.headers.get("x-real-ip")):
        return real
    return request.client.host if request.client else "unknown"


def rate_limit(key: str, limit: int, window: timedelta) -> None:
    """Fixed window in Postgres, shared by every API replica.

    Uses its own transaction so an attempt still counts when the request then fails.
    """
    now = utcnow()
    with transaction() as db:
        row = insert(RateLimit).values(key=key[:200], window_start=now, count=1)
        expired = RateLimit.window_start < now - window
        count = db.scalar(
            row.on_conflict_do_update(
                index_elements=["key"],
                set_={
                    "count": case((expired, 1), else_=RateLimit.count + 1),
                    "window_start": case((expired, now), else_=RateLimit.window_start),
                },
            ).returning(RateLimit.count)
        )
    if count and count > limit:
        raise HTTPException(429, "Too many attempts. Wait a few minutes and try again.")


def owned_run(db: Session, me: Principal, run_id: uuid.UUID, *, lock: bool = False) -> Run:
    query = select(Run).where(Run.id == run_id, Run.workspace_id == me.workspace.id)
    run = db.scalar(query.with_for_update() if lock else query)
    if run is None:
        raise HTTPException(404, "Run not found.")
    return run


def owned_connection(db: Session, me: Principal, connection_id: uuid.UUID, kind: str | None = None) -> Connection:
    connection = db.scalar(
        select(Connection).where(Connection.id == connection_id, Connection.workspace_id == me.workspace.id)
    )
    if connection is None or (kind and connection.kind != kind):
        raise HTTPException(404, "Connection not found.")
    return connection
