import pytest
from fastapi.testclient import TestClient

from rag_pipeline.api.main import create_app
from rag_pipeline.config import get_settings


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def client() -> TestClient:
    with TestClient(create_app()) as c:
        yield c
