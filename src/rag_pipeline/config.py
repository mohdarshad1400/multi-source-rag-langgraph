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
    # Capped at 3: each retry runs the full rewrite -> verify loop again, which costs
    # 4 LLM calls and stays inside LangGraph's default recursion limit of 25 steps.
    max_retries: int = Field(default=2, ge=0, le=3)
    min_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    max_parent_docs: int = Field(default=4, ge=1, le=10)


# Collection name -> what it contains. The query rewrite agent reads these
# descriptions to decide where to search. Override with the COLLECTIONS env var (JSON).
DEFAULT_COLLECTIONS = {
    "hr_policies": "Employee handbook, leave, benefits, travel and expense policies",
    "finance_reports": "Annual and quarterly reports, revenue, costs and financial results",
    "product_docs": "Product manuals, features, setup guides and troubleshooting",
}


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
    collections: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_COLLECTIONS))

    database_url: SecretStr = SecretStr("postgresql://rag:rag@localhost:5432/rag")
    # Query logs are useful but not required to answer; turn off where there is no database.
    query_logging_enabled: bool = True


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance. Use as a FastAPI dependency."""
    return Settings()
