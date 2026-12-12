from pathlib import Path

import pytest

from rag_pipeline.ingestion.chunker import ParentChildChunker
from rag_pipeline.ingestion.models import ChunkType, ParsedDocument
from rag_pipeline.ingestion.pipeline import IngestionPipeline
from tests.ingestion.conftest import SAMPLE_MARKDOWN, word_counter


class FakeParser:
    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on

    def parse(self, path: Path, collection: str) -> ParsedDocument:
        if self.fail_on and path.name == self.fail_on:
            raise RuntimeError("corrupt file")
        return ParsedDocument(
            source_path=path.as_posix(),
            title="Handbook",
            collection=collection,
            markdown=SAMPLE_MARKDOWN,
        )


class FakeEmbedder:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.inputs.extend(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeIndexer:
    def __init__(self) -> None:
        self.uploaded = []
        self.deleted: list[str] = []

    def delete_document(self, doc_id: str) -> int:
        self.deleted.append(doc_id)
        return 0

    def upload(self, chunks) -> int:
        self.uploaded.extend(chunks)
        return len(chunks)


@pytest.fixture
def chunker() -> ParentChildChunker:
    return ParentChildChunker(
        parent_max_tokens=60,
        child_max_tokens=15,
        child_overlap_tokens=5,
        token_counter=word_counter,
    )


def test_only_children_get_embeddings(chunker, tmp_path):
    embedder, indexer = FakeEmbedder(), FakeIndexer()
    pipeline = IngestionPipeline(FakeParser(), chunker, embedder, indexer)

    pipeline.ingest_file(tmp_path / "handbook.pdf", "hr_policies")

    children = [c for c in indexer.uploaded if c.chunk_type == ChunkType.CHILD]
    parents = [c for c in indexer.uploaded if c.chunk_type == ChunkType.PARENT]
    assert all(c.content_vector for c in children)
    assert all(c.content_vector is None for c in parents)
    assert len(embedder.inputs) == len(children)


def test_old_chunks_are_deleted_before_upload(chunker, tmp_path):
    indexer = FakeIndexer()
    pipeline = IngestionPipeline(FakeParser(), chunker, FakeEmbedder(), indexer)

    pipeline.ingest_file(tmp_path / "handbook.pdf", "hr_policies")

    assert indexer.deleted == [indexer.uploaded[0].doc_id]


def test_embedding_text_includes_section_heading(chunker, tmp_path):
    embedder = FakeEmbedder()
    pipeline = IngestionPipeline(FakeParser(), chunker, embedder, FakeIndexer())

    pipeline.ingest_file(tmp_path / "handbook.pdf", "hr_policies")

    assert any("Leave Policy" in text.split("\n")[0] for text in embedder.inputs)


def test_one_bad_file_does_not_stop_the_batch(chunker, tmp_path):
    for name in ("a.pdf", "broken.pdf", "c.pdf", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    pipeline = IngestionPipeline(
        FakeParser(fail_on="broken.pdf"), chunker, FakeEmbedder(), FakeIndexer()
    )

    report = pipeline.ingest_directory(tmp_path, "hr_policies")

    assert report.files_processed == 2
    assert len(report.failed_files) == 1
    assert report.failed_files[0].endswith("broken.pdf")
    assert report.chunks_indexed > 0
