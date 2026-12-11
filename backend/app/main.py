import time
import uuid
from collections.abc import Awaitable, Callable

import structlog
from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from sqlalchemy import func, select

from app.api import auth, connections, runs, usage
from app.api.deps import Db, check_origin
from app.config import get_settings
from app.db.models import Run
from app.logging import configure_logging

REQUESTS = Counter("http_requests_total", "Requests", ["method", "route", "status"])
LATENCY = Histogram("http_request_seconds", "Time to response headers", ["route"])
RUNS = Gauge("runs", "Runs by status", ["status"])
STATUSES = ("queued", "running", "awaiting_answers", "awaiting_approval", "completed", "failed", "cancelled")

log = structlog.get_logger()


def create_app() -> FastAPI:
    configure_logging()
    production = get_settings().environment == "production"
    app = FastAPI(title="Groundplan", version="1.0.0", docs_url=None if production else "/api/docs",
                  redoc_url=None, openapi_url=None if production else "/api/openapi.json")  # fmt: skip
    api = APIRouter(prefix="/api", dependencies=[Depends(check_origin)])
    for module in (auth, runs, connections, usage):
        api.include_router(module.router)
    app.include_router(api)

    @app.middleware("http")
    async def observe(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id, started = uuid.uuid4().hex, time.perf_counter()
        with structlog.contextvars.bound_contextvars(request_id=request_id):
            status = 500
            try:
                response = await call_next(request)
                status = response.status_code
                response.headers["X-Request-ID"] = request_id
                response.headers["X-Content-Type-Options"] = "nosniff"
                response.headers.setdefault("Cache-Control", "no-store")
                return response
            finally:
                route = getattr(request.scope.get("route"), "path", "unmatched")
                elapsed = time.perf_counter() - started
                REQUESTS.labels(request.method, route, status).inc()
                LATENCY.labels(route).observe(elapsed)
                if route not in ("/healthz", "/metrics"):
                    log.info("request", method=request.method, route=route, status=status, ms=round(elapsed * 1000))

    @app.exception_handler(RequestValidationError)
    async def invalid(_request: Request, exc: RequestValidationError) -> JSONResponse:
        """One readable sentence, and never the submitted values, which may include a password."""
        first = exc.errors()[0]
        field = next((str(p) for p in reversed(first["loc"]) if isinstance(p, str)), "request")
        message = first["msg"].removeprefix("Value error, ")
        return JSONResponse(jsonable_encoder({"detail": f"{field}: {message}"}), status_code=422)

    @app.get("/healthz")
    def healthz(db: Db) -> dict[str, str]:
        db.execute(select(1))
        return {"status": "ok"}

    @app.get("/metrics")  # not routed by the public proxy
    def metrics(db: Db) -> Response:
        counts = {status: n for status, n in db.execute(select(Run.status, func.count()).group_by(Run.status))}
        for status in STATUSES:
            RUNS.labels(status).set(counts.get(status, 0))
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
