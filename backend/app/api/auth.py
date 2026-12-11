from datetime import timedelta
from typing import Annotated

from fastapi import APIRouter, Cookie, HTTPException, Request, Response
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError

from app.accounts import create_account
from app.api.deps import COOKIE, Db, Me, Principal, client_ip, rate_limit
from app.config import get_settings
from app.db.models import Membership, User, UserSession, Workspace
from app.db.runs import utcnow
from app.security import new_token, token_digest, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=200)


class MeOut(BaseModel):
    email: str
    workspace: str


def _me(principal: Principal) -> MeOut:
    return MeOut(email=principal.user.email, workspace=principal.workspace.name)


def _start_session(db: Db, response: Response, user: User) -> None:
    settings = get_settings()
    token, lifetime = new_token(), timedelta(days=settings.session_days)
    db.execute(delete(UserSession).where(UserSession.expires_at < func.now()))
    db.add(UserSession(token_digest=token_digest(token), user_id=user.id, expires_at=utcnow() + lifetime))
    response.set_cookie(
        COOKIE, token, max_age=int(lifetime.total_seconds()), httponly=True, samesite="lax",
        secure=settings.cookie_secure, path="/",
    )  # fmt: skip


@router.post("/register", status_code=201)
def register(body: Credentials, request: Request, response: Response, db: Db) -> MeOut:
    settings = get_settings()
    if not settings.signup_open:
        raise HTTPException(403, "Sign-up is turned off on this server.")
    rate_limit(f"register:{client_ip(request)}", 10, timedelta(hours=1))
    email = body.email.lower()
    try:
        user, workspace = create_account(db, email, body.password)
    except IntegrityError as exc:
        raise HTTPException(409, "That email already has an account. Sign in instead.") from exc
    _start_session(db, response, user)
    return _me(Principal(user, workspace))


@router.post("/login")
def login(body: Credentials, request: Request, response: Response, db: Db) -> MeOut:
    email = body.email.lower()
    rate_limit(f"login-ip:{client_ip(request)}", 30, timedelta(minutes=15))
    rate_limit(f"login:{client_ip(request)}:{email}", 10, timedelta(minutes=15))
    # Higher, so that one attacker can't easily lock someone out, but guessing from many IPs still stops.
    rate_limit(f"login-all:{email}", 100, timedelta(minutes=15))
    user = db.scalar(select(User).where(User.email == email))
    if not verify_password(body.password, user.password_hash if user else None) or user is None:
        raise HTTPException(401, "That email and password don't match.")
    _start_session(db, response, user)
    workspace = db.scalars(
        select(Workspace).join(Membership).where(Membership.user_id == user.id).order_by(Workspace.created_at)
    ).first()
    if workspace is None:
        raise HTTPException(403, "This account has no workspace.")
    return _me(Principal(user, workspace))


@router.post("/logout", status_code=204)
def logout(response: Response, db: Db, groundplan_session: Annotated[str | None, Cookie()] = None) -> None:
    if groundplan_session:
        db.execute(delete(UserSession).where(UserSession.token_digest == token_digest(groundplan_session)))
    response.delete_cookie(COOKIE, path="/")


@router.get("/me")
def me(principal: Me) -> MeOut:
    return _me(principal)
