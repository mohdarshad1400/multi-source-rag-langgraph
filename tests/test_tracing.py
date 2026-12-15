import logging

import pytest
from langsmith.utils import get_env_var

from rag_pipeline.core.tracing import graph_run_config, log_tracing_status


@pytest.fixture(autouse=True)
def _reset_langsmith_env_cache():
    # langsmith caches env lookups; clear it so each test sees its own env
    get_env_var.cache_clear()
    yield
    get_env_var.cache_clear()


def test_run_config_carries_request_id():
    config = graph_run_config("req-9", "dev")
    assert config == {"run_name": "rag-query", "tags": ["dev"], "metadata": {"request_id": "req-9"}}


def test_tracing_off_by_default(monkeypatch):
    for name in (
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_TRACING_V2",
        "LANGCHAIN_TRACING",
    ):
        monkeypatch.delenv(name, raising=False)
    assert log_tracing_status() is False


def test_warns_when_tracing_on_without_api_key(monkeypatch, caplog):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    with caplog.at_level(logging.WARNING):
        assert log_tracing_status() is True
    assert "LANGSMITH_API_KEY is empty" in caplog.text
