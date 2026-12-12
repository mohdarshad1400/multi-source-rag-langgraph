"""Data models shared across the ingestion steps."""

import hashlib
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class ChunkType(StrEnum):
    PARENT = "parent"
    CHILD = "child"


class ParsedDocument(BaseModel):
    """Output of the parser: the document as markdown plus basic metadata."""

    source_path: str
    title: str
    collection: str
    markdown: str
    page_count: int = 0

    @property
    def doc_id(self) -> str:
        """Stable id from the source path, so re-ingesting a file replaces its old chunks."""
        return hashlib.sha1(self.source_path.encode("utf-8")).hexdigest()[:16]


class Chunk(BaseModel):
    """One record in the search index.

    Child chunks are small and carry an embedding; they are what vector search matches.
    Parent chunks are larger and have no embedding; after a child matches, we fetch
    its parent to give the LLM fuller context.
    """

    id: str
    doc_id: str
    chunk_type: ChunkType
    parent_id: str | None = None
    content: str
    title: str
    section: str = ""
    collection: str
    source_path: str
    page_number: int = 1
    content_vector: list[float] | None = None
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def to_search_document(self) -> dict:
        doc = self.model_dump(mode="json", exclude_none=True)
        doc["chunk_type"] = self.chunk_type.value
        return doc
