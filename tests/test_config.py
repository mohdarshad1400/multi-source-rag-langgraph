import pytest
from pydantic import ValidationError

from rag_pipeline.config import Settings


def test_nested_env_vars_are_loaded(monkeypatch):
    monkeypatch.setenv("AZURE_SEARCH__INDEX_NAME", "finance-docs")
    monkeypatch.setenv("PIPELINE__MAX_RETRIES", "3")
    settings = Settings(_env_file=None)
    assert settings.azure_search.index_name == "finance-docs"
    assert settings.pipeline.max_retries == 3


def test_secrets_are_masked(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI__API_KEY", "super-secret")
    settings = Settings(_env_file=None)
    assert "super-secret" not in repr(settings)
    assert settings.azure_openai.api_key.get_secret_value() == "super-secret"


def test_default_collections_are_set():
    settings = Settings(_env_file=None)
    assert "hr_policies" in settings.collections


def test_collections_can_be_overridden_with_json(monkeypatch):
    monkeypatch.setenv("COLLECTIONS", '{"legal": "Contracts and NDAs"}')
    settings = Settings(_env_file=None)
    assert settings.collections == {"legal": "Contracts and NDAs"}


def test_invalid_confidence_is_rejected(monkeypatch):
    monkeypatch.setenv("PIPELINE__MIN_CONFIDENCE", "1.5")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
