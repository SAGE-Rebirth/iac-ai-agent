from datetime import date

from fastapi import APIRouter
from pydantic import BaseModel
from sqlalchemy import func, select

from app.api.deps import Db, Me
from app.config import get_settings
from app.db.models import Run
from app.db.runs import month_start
from app.llm.demo import scenario_request

router = APIRouter(tags=["usage"])


class Day(BaseModel):
    day: date
    runs: int
    tokens: int


class UsageOut(BaseModel):
    runs: int
    runs_limit: int
    tokens: int
    tokens_limit: int
    validated: int
    completed: int
    days: list[Day]


class MetaOut(BaseModel):
    llm_mode: str
    model: str | None
    demo_request: str | None
    allow_signup: bool


@router.get("/meta")
def meta() -> MetaOut:
    settings = get_settings()
    demo = settings.effective_llm_mode == "demo"
    return MetaOut(
        llm_mode=settings.effective_llm_mode, model=None if demo else settings.llm_model,
        demo_request=scenario_request() if demo else None, allow_signup=settings.signup_open,
    )  # fmt: skip


@router.get("/usage")
def usage(db: Db, me: Me) -> UsageOut:
    mine = (Run.workspace_id == me.workspace.id, Run.created_at >= month_start())
    day = func.date(func.timezone("UTC", Run.created_at))
    rows = db.execute(
        select(day, func.count(), func.coalesce(func.sum(Run.tokens), 0)).where(*mine).group_by(day).order_by(day)
    ).all()
    completed, validated = db.execute(
        select(func.count().filter(Run.status == "completed"), func.count().filter(Run.verdict == "validated")).where(
            *mine
        )
    ).one()
    days = [Day(day=d, runs=r, tokens=int(t)) for d, r, t in rows]
    return UsageOut(
        runs=sum(d.runs for d in days), runs_limit=me.workspace.monthly_runs,
        tokens=sum(d.tokens for d in days), tokens_limit=me.workspace.monthly_tokens,
        validated=validated, completed=completed, days=days,
    )  # fmt: skip
