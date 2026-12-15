import pytest
from fastapi.testclient import TestClient

from rag_pipeline.api.main import create_app
from rag_pipeline.config import get_settings


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch):
    # Tests never connect to a real database unless they ask for one.
    monkeypatch.setenv("QUERY_LOGGING_ENABLED", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def client() -> TestClient:
    with TestClient(create_app()) as c:
        yield c
