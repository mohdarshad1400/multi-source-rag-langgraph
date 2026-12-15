from pydantic import BaseModel, Field, field_validator

from rag_pipeline.retrieval.models import SourceRef


class QueryRequest(BaseModel):
    question: str = Field(
        min_length=3, max_length=2000, examples=["How many paid leave days do I get?"]
    )

    @field_validator("question", mode="before")
    @classmethod
    def strip(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class QueryResponse(BaseModel):
    answer: str
    grounded: bool
    confidence: float = Field(description="Share of answer claims supported by the sources (0-1)")
    sources: list[SourceRef]
    rewritten_query: str
    collections: list[str]
    retries: int
    request_id: str
    latency_ms: int
