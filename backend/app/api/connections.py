import uuid
from datetime import datetime, timedelta
from typing import Annotated, Any, Literal

import boto3
import structlog
import yaml
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field, SecretStr, field_validator
from sqlalchemy import func, select

from app.api.deps import Db, Me, owned_connection, rate_limit
from app.db.models import Connection, Workspace
from app.security import encrypt, new_token
from app.sources.aws import REGION, ROLE_ARN, assume_role, role_template, scan
from app.sources.repo import SourceError

log = structlog.get_logger()
router = APIRouter(prefix="/connections", tags=["connections"])
MAX_CONNECTIONS = 20


class GitHubIn(BaseModel):
    kind: Literal["github"]
    name: str = Field(min_length=1, max_length=80)
    token: SecretStr = Field(min_length=20, max_length=400)


class AwsIn(BaseModel):
    """The role comes later: its trust policy needs the external ID this creates."""

    kind: Literal["aws"]
    name: str = Field(min_length=1, max_length=80)
    region: str

    @field_validator("region")
    @classmethod
    def valid_region(cls, value: str) -> str:
        if not REGION.fullmatch(value):
            raise ValueError("Use a region such as us-east-1")
        return value


class RoleIn(BaseModel):
    role_arn: str

    @field_validator("role_arn")
    @classmethod
    def valid_arn(cls, value: str) -> str:
        if not ROLE_ARN.fullmatch(value.strip()):
            raise ValueError("Use a role ARN such as arn:aws:iam::123456789012:role/name")
        return value.strip()


class ConnectionOut(BaseModel):
    id: uuid.UUID
    kind: str
    name: str
    config: dict[str, Any]
    created_at: datetime


class ScanOut(BaseModel):
    counts: dict[str, int]
    gaps: list[str]


def _out(c: Connection) -> ConnectionOut:
    return ConnectionOut(id=c.id, kind=c.kind, name=c.name, config=c.config, created_at=c.created_at)


@router.get("")
def list_connections(db: Db, me: Me) -> list[ConnectionOut]:
    query = select(Connection).where(Connection.workspace_id == me.workspace.id).order_by(Connection.created_at)
    return [_out(c) for c in db.scalars(query)]


@router.post("", status_code=201)
def create(body: Annotated[GitHubIn | AwsIn, Field(discriminator="kind")], db: Db, me: Me) -> ConnectionOut:
    # Lock the workspace so parallel requests can't slip past the limit together.
    db.execute(select(Workspace.id).where(Workspace.id == me.workspace.id).with_for_update())
    count = db.scalar(select(func.count()).where(Connection.workspace_id == me.workspace.id)) or 0
    if count >= MAX_CONNECTIONS:
        raise HTTPException(409, f"A workspace can have {MAX_CONNECTIONS} connections. Remove one first.")
    connection = Connection(workspace_id=me.workspace.id, kind=body.kind, name=body.name, config={})
    if isinstance(body, GitHubIn):
        connection.encrypted_secret = encrypt(body.token.get_secret_value())
    else:
        # Generated here, never chosen by the user: this is what prevents confused-deputy access.
        connection.config = {"region": body.region, "external_id": new_token(), "role_arn": None}
    db.add(connection)
    db.flush()
    log.info("connection_created", connection_id=str(connection.id), kind=body.kind, user_id=str(me.user.id))
    return _out(connection)


@router.delete("/{connection_id}", status_code=204)
def remove(connection_id: uuid.UUID, db: Db, me: Me) -> None:
    db.delete(owned_connection(db, me, connection_id))
    log.info("connection_removed", connection_id=str(connection_id), user_id=str(me.user.id))


@router.get("/{connection_id}/role-template")
def template(connection_id: uuid.UUID, db: Db, me: Me) -> Response:
    connection = owned_connection(db, me, connection_id, "aws")
    try:
        arn = boto3.client("sts", region_name=connection.config["region"]).get_caller_identity()["Arn"]
    except (ClientError, BotoCoreError) as exc:
        raise HTTPException(409, "This server has no AWS identity yet. See docs/aws.md.") from exc
    # Trust the account; the external ID restricts which connection can use the role.
    partition, account = arn.split(":")[1], arn.split(":")[4]
    body = yaml.safe_dump(role_template(f"arn:{partition}:iam::{account}:root", connection.config["external_id"]),
                          sort_keys=False)  # fmt: skip
    headers = {"Content-Disposition": 'attachment; filename="groundplan-role.yaml"'}
    return Response(body, media_type="application/yaml", headers=headers)


@router.put("/{connection_id}/role")
def set_role(connection_id: uuid.UUID, body: RoleIn, db: Db, me: Me) -> ConnectionOut:
    connection = owned_connection(db, me, connection_id, "aws")
    connection.config = {**connection.config, "role_arn": body.role_arn}
    log.info("connection_role_set", connection_id=str(connection_id), role_arn=body.role_arn, user_id=str(me.user.id))
    return _out(connection)


@router.post("/{connection_id}/test")
def test(connection_id: uuid.UUID, db: Db, me: Me) -> ScanOut:
    rate_limit(f"scan:{me.workspace.id}", 10, timedelta(minutes=10))
    config = owned_connection(db, me, connection_id, "aws").config
    if not config["role_arn"]:
        raise HTTPException(409, "Add the role ARN first.")
    try:
        inventory = scan(assume_role(config["role_arn"], config["external_id"], config["region"]), config["region"])
    except SourceError as exc:
        raise HTTPException(422, str(exc)) from exc
    return ScanOut(counts={k: len(v) for k, v in inventory.resources.items()}, gaps=inventory.gaps)
