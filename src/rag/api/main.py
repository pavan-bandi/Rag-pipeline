"""FastAPI app. Wires routes, observability, lifespan."""
from __future__ import annotations

from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from structlog.contextvars import bind_contextvars, clear_contextvars

from rag.api.routes import ingest, query
from rag.config import get_settings
from rag.logging import configure_logging, get_logger
from rag.metrics import inflight_requests
from rag.storage import object_store
from rag.storage import weaviate_client as wv

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging()
    s = get_settings()
    log.info("startup", env=s.env, gen_model=s.anthropic_gen_model)

    # Best-effort bootstrap; safe to re-run.
    try:
        object_store.ensure_bucket()
    except Exception as e:  # noqa: BLE001
        log.warning("startup.minio_bootstrap_failed", error=str(e))
    try:
        client = wv.connect()
        try:
            wv.ensure_schema(client)
        finally:
            client.close()
    except Exception as e:  # noqa: BLE001
        log.warning("startup.weaviate_bootstrap_failed", error=str(e))

    yield
    log.info("shutdown")


app = FastAPI(
    title="rag-10m",
    description="Production-grade zero-hallucination RAG at 10M-document scale",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or str(uuid4())
    bind_contextvars(request_id=rid, path=request.url.path, method=request.method)
    inflight_requests.inc()
    try:
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        return response
    finally:
        inflight_requests.dec()
        clear_contextvars()


# --- Health --------------------------------------------------------------- #


@app.get("/health/live", response_class=PlainTextResponse)
def live() -> str:
    return "ok"


@app.get("/health/ready")
def ready() -> dict:
    """Cheap upstream check. Caller decides what's a hard failure."""
    state: dict = {"weaviate": False, "minio": False}
    try:
        client = wv.connect()
        try:
            state["weaviate"] = client.is_ready()
        finally:
            client.close()
    except Exception as e:  # noqa: BLE001
        state["weaviate_error"] = str(e)
    try:
        object_store.get_client().bucket_exists(get_settings().minio_bucket)
        state["minio"] = True
    except Exception as e:  # noqa: BLE001
        state["minio_error"] = str(e)
    state["ok"] = all(v for k, v in state.items() if k in ("weaviate", "minio"))
    return state


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# --- Routers -------------------------------------------------------------- #
app.include_router(ingest.router, prefix="/ingest", tags=["ingest"])
app.include_router(query.router,  prefix="/query",  tags=["query"])
