"""FastAPI application factory."""

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response

from rag_pipeline import __version__
from rag_pipeline.api.routes import health, query
from rag_pipeline.config import get_settings
from rag_pipeline.core.logging import configure_logging, request_id_var
from rag_pipeline.core.tracing import log_tracing_status
from rag_pipeline.storage.query_logs import build_query_log_store

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("starting service", extra={"extra_fields": {"env": settings.environment}})
    log_tracing_status()
    app.state.query_log_store = build_query_log_store(settings)
    yield
    app.state.query_log_store.close()
    logger.info("shutting down service")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Multi-Source RAG Pipeline",
        version=__version__,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        duration_ms = round((time.perf_counter() - start) * 1000, 1)
        response.headers["x-request-id"] = request_id
        logger.info(
            "request completed",
            extra={
                "extra_fields": {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": duration_ms,
                }
            },
        )
        return response

    app.include_router(health.router)
    app.include_router(query.router)
    return app


app = create_app()
