"""Query logs in Postgres.

Every /query call is saved with the question, answer, confidence, sources and latency.
This is what we review to find bad answers: low confidence or ungrounded queries
show which documents are missing or which prompts need work.

Logging must never break an answer, so every write failure is caught and logged.
"""

import logging
from datetime import UTC, datetime
from typing import Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from rag_pipeline.config import Settings

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS query_logs (
    id              BIGSERIAL PRIMARY KEY,
    request_id      TEXT        NOT NULL,
    question        TEXT        NOT NULL,
    rewritten_query TEXT,
    collections     TEXT[]      NOT NULL DEFAULT '{}',
    answer          TEXT,
    grounded        BOOLEAN,
    confidence      REAL,
    retry_count     INTEGER     NOT NULL DEFAULT 0,
    sources         JSONB       NOT NULL DEFAULT '[]',
    latency_ms      INTEGER     NOT NULL,
    error           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_query_logs_created_at ON query_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_logs_request_id ON query_logs (request_id);
-- small index for the review query "show me recent answers that failed verification"
CREATE INDEX IF NOT EXISTS idx_query_logs_not_grounded
    ON query_logs (created_at DESC) WHERE grounded = false;
"""

INSERT_SQL = """
INSERT INTO query_logs (
    request_id, question, rewritten_query, collections, answer, grounded,
    confidence, retry_count, sources, latency_ms, error, created_at
) VALUES (
    %(request_id)s, %(question)s, %(rewritten_query)s, %(collections)s, %(answer)s,
    %(grounded)s, %(confidence)s, %(retry_count)s, %(sources)s, %(latency_ms)s,
    %(error)s, %(created_at)s
)
"""


class QueryLogEntry(BaseModel):
    request_id: str
    question: str
    rewritten_query: str | None = None
    collections: list[str] = Field(default_factory=list)
    answer: str | None = None
    grounded: bool | None = None
    confidence: float | None = None
    retry_count: int = 0
    sources: list[dict] = Field(default_factory=list)
    latency_ms: int
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class QueryLogStore(Protocol):
    def save(self, entry: QueryLogEntry) -> None: ...
    def close(self) -> None: ...


class NullQueryLogStore:
    """Used when logging is off or the database is unreachable at startup."""

    def save(self, entry: QueryLogEntry) -> None:
        return None

    def close(self) -> None:
        return None


class PostgresQueryLogStore:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def ensure_schema(self) -> None:
        # CREATE ... IF NOT EXISTS makes this safe to run on every startup.
        with self._pool.connection() as conn:
            conn.execute(SCHEMA_SQL)

    def save(self, entry: QueryLogEntry) -> None:
        try:
            params = entry.model_dump()
            params["sources"] = Jsonb(entry.sources)
            with self._pool.connection() as conn:
                conn.execute(INSERT_SQL, params)
        except Exception:
            logger.exception(
                "failed to save query log", extra={"extra_fields": {"request_id": entry.request_id}}
            )

    def close(self) -> None:
        self._pool.close()


def build_query_log_store(settings: Settings, connect_timeout: float = 5.0) -> QueryLogStore:
    """Connect to Postgres at startup. If it is down, keep serving answers without logs."""
    if not settings.query_logging_enabled:
        logger.info("query logging disabled")
        return NullQueryLogStore()

    pool = ConnectionPool(
        settings.database_url.get_secret_value(),
        min_size=1,
        max_size=5,
        open=False,
        timeout=connect_timeout,
    )
    try:
        pool.open(wait=True, timeout=connect_timeout)
        store = PostgresQueryLogStore(pool)
        store.ensure_schema()
    except Exception:
        logger.exception("could not connect to Postgres; query logging is off")
        pool.close()
        return NullQueryLogStore()

    logger.info("query logging enabled")
    return store
