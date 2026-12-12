"""Ingestion pipeline: ties parser, chunker, embedder and indexer together.

Each step is passed in through a small Protocol, so tests can swap in fakes and
run without any Azure resources.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from rag_pipeline.ingestion.chunker import ParentChildChunker
from rag_pipeline.ingestion.models import Chunk, ChunkType, ParsedDocument
from rag_pipeline.ingestion.parser import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)


class Parser(Protocol):
    def parse(self, path: Path, collection: str) -> ParsedDocument: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Indexer(Protocol):
    def delete_document(self, doc_id: str) -> int: ...
    def upload(self, chunks: list[Chunk]) -> int: ...


@dataclass
class IngestionReport:
    files_processed: int = 0
    chunks_indexed: int = 0
    failed_files: list[str] = field(default_factory=list)


class IngestionPipeline:
    def __init__(
        self,
        parser: Parser,
        chunker: ParentChildChunker,
        embedder: Embedder,
        indexer: Indexer,
    ) -> None:
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder
        self._indexer = indexer

    def ingest_file(self, path: Path, collection: str) -> int:
        doc = self._parser.parse(path, collection)
        chunks = self._chunker.chunk(doc)

        # Only child chunks get embeddings; parents are fetched by id at query time.
        children = [c for c in chunks if c.chunk_type == ChunkType.CHILD]
        vectors = self._embedder.embed([self._embedding_text(c) for c in children])
        for chunk, vector in zip(children, vectors, strict=True):
            chunk.content_vector = vector

        removed = self._indexer.delete_document(doc.doc_id)
        indexed = self._indexer.upload(chunks)
        logger.info(
            "file ingested",
            extra={
                "extra_fields": {
                    "path": str(path),
                    "parents": len(chunks) - len(children),
                    "children": len(children),
                    "replaced": removed,
                }
            },
        )
        return indexed

    def ingest_directory(self, directory: Path, collection: str) -> IngestionReport:
        report = IngestionReport()
        files = sorted(p for p in directory.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
        for path in files:
            try:
                report.chunks_indexed += self.ingest_file(path, collection)
                report.files_processed += 1
            except Exception:
                # One bad file should not stop the whole batch.
                logger.exception(
                    "failed to ingest file", extra={"extra_fields": {"path": str(path)}}
                )
                report.failed_files.append(str(path))
        return report

    @staticmethod
    def _embedding_text(chunk: Chunk) -> str:
        """Prefix the section heading so the vector knows what the chunk is about."""
        if chunk.section:
            return f"{chunk.title} | {chunk.section}\n\n{chunk.content}"
        return f"{chunk.title}\n\n{chunk.content}"
