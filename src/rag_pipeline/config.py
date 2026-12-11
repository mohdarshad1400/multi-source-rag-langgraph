"""Application settings, loaded from environment variables or a .env file.

Settings are grouped per Azure service so each client only receives what it needs.
Secrets use SecretStr so they never show up in logs or reprs.
"""

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AzureOpenAISettings(BaseModel):
    endpoint: str = ""
    api_key: SecretStr = SecretStr("")
    api_version: str = "2024-10-21"
    chat_deployment: str = "gpt-4o"
    embedding_deployment: str = "text-embedding-3-large"
    embedding_dimensions: int = 3072


class AzureSearchSettings(BaseModel):
    endpoint: str = ""
    api_key: SecretStr = SecretStr("")
    index_name: str = "enterprise-docs"
    top_k: int = Field(default=8, ge=1, le=50)


class DocumentIntelligenceSettings(BaseModel):
    endpoint: str = ""
    api_key: SecretStr = SecretStr("")
    model_id: str = "prebuilt-layout"


class PipelineSettings(BaseModel):
    max_retries: int = Field(default=2, ge=0, le=5)
    min_confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app_name: str = "multi-source-rag"
    environment: Literal["local", "dev", "staging", "prod"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    azure_openai: AzureOpenAISettings = AzureOpenAISettings()
    azure_search: AzureSearchSettings = AzureSearchSettings()
    doc_intelligence: DocumentIntelligenceSettings = DocumentIntelligenceSettings()
    pipeline: PipelineSettings = PipelineSettings()

    database_url: SecretStr = SecretStr("postgresql://rag:rag@localhost:5432/rag")


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance. Use as a FastAPI dependency."""
    return Settings()
