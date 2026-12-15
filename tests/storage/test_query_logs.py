import os

import pytest

from rag_pipeline.config import Settings
from rag_pipeline.storage.query_logs import (
    NullQueryLogStore,
    PostgresQueryLogStore,
    QueryLogEntry,
    build_query_log_store,
)


def entry(**overrides) -> QueryLogEntry:
    base = dict(
        request_id="req-1",
        question="How many leave days?",
        rewritten_query="annual paid leave",
        collections=["hr_policies"],
        answer="24 days [1].",
        grounded=True,
        confidence=1.0,
        retry_count=0,
        sources=[{"title": "Handbook", "page_number": 3}],
        latency_ms=1200,
    )
    base.update(overrides)
    return QueryLogEntry(**base)


class BrokenPool:
    def connection(self):
        raise ConnectionError("database is down")


def test_save_never_raises_when_database_fails():
    PostgresQueryLogStore(BrokenPool()).save(entry())  # must not raise


def test_disabled_logging_uses_null_store(monkeypatch):
    monkeypatch.setenv("QUERY_LOGGING_ENABLED", "false")
    assert isinstance(build_query_log_store(Settings(_env_file=None)), NullQueryLogStore)


def test_unreachable_database_falls_back_to_null_store(monkeypatch):
    monkeypatch.setenv("QUERY_LOGGING_ENABLED", "true")
    monkeypatch.setenv("DATABASE_URL", "postgresql://rag:rag@127.0.0.1:1/rag")
    store = build_query_log_store(Settings(_env_file=None), connect_timeout=1)
    assert isinstance(store, NullQueryLogStore)


# ---- integration tests: run only when a real Postgres is available (CI sets this) ----

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(not TEST_DATABASE_URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture
def pg_store(monkeypatch):
    monkeypatch.setenv("QUERY_LOGGING_ENABLED", "true")
    monkeypatch.setenv("DATABASE_URL", TEST_DATABASE_URL)
    store = build_query_log_store(Settings(_env_file=None))
    assert isinstance(store, PostgresQueryLogStore)
    with store._pool.connection() as conn:
        conn.execute("TRUNCATE query_logs")
    yield store
    store.close()


@needs_postgres
def test_entry_is_written_to_postgres(pg_store):
    pg_store.save(entry(request_id="req-pg"))

    with pg_store._pool.connection() as conn:
        row = conn.execute(
            "SELECT question, collections, grounded, confidence, sources, latency_ms "
            "FROM query_logs WHERE request_id = 'req-pg'"
        ).fetchone()

    assert row[0] == "How many leave days?"
    assert row[1] == ["hr_policies"]
    assert row[2] is True
    assert row[3] == pytest.approx(1.0)
    assert row[4] == [{"title": "Handbook", "page_number": 3}]
    assert row[5] == 1200


@needs_postgres
def test_failed_query_entry_with_nulls_is_written(pg_store):
    pg_store.save(
        QueryLogEntry(request_id="req-err", question="q", latency_ms=50, error="TimeoutError")
    )
    with pg_store._pool.connection() as conn:
        row = conn.execute(
            "SELECT error, grounded, answer FROM query_logs WHERE request_id = 'req-err'"
        ).fetchone()
    assert row == ("TimeoutError", None, None)


@needs_postgres
def test_schema_setup_is_safe_to_run_twice(pg_store):
    pg_store.ensure_schema()
    pg_store.ensure_schema()
