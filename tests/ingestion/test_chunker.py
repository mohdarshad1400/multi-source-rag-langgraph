import pytest

from rag_pipeline.ingestion.chunker import ParentChildChunker
from rag_pipeline.ingestion.models import ChunkType, ParsedDocument
from tests.ingestion.conftest import word_counter


def make_chunker(**kwargs) -> ParentChildChunker:
    defaults = dict(
        parent_max_tokens=60,
        child_max_tokens=15,
        child_overlap_tokens=5,
        token_counter=word_counter,
    )
    defaults.update(kwargs)
    return ParentChildChunker(**defaults)


def test_every_child_points_to_an_existing_parent(sample_doc):
    chunks = make_chunker().chunk(sample_doc)
    parent_ids = {c.id for c in chunks if c.chunk_type == ChunkType.PARENT}
    children = [c for c in chunks if c.chunk_type == ChunkType.CHILD]

    assert parent_ids
    assert children
    assert all(c.parent_id in parent_ids for c in children)


def test_sections_follow_heading_hierarchy(sample_doc):
    chunks = make_chunker().chunk(sample_doc)
    sections = {c.section for c in chunks}
    assert "Employee Handbook > Leave Policy" in sections
    assert "Employee Handbook > Leave Policy > Sick Leave" in sections


def test_page_number_increases_after_page_break(sample_doc):
    chunks = make_chunker().chunk(sample_doc)
    sick_leave = next(c for c in chunks if c.section.endswith("Sick Leave"))
    leave_policy = next(c for c in chunks if c.section.endswith("Leave Policy"))
    assert leave_policy.page_number == 1
    assert sick_leave.page_number == 2


def test_table_is_never_split(sample_doc):
    chunks = make_chunker(child_max_tokens=8, child_overlap_tokens=0).chunk(sample_doc)
    table_chunks = [c for c in chunks if "<table>" in c.content]
    assert table_chunks
    for chunk in table_chunks:
        assert "</table>" in chunk.content


def test_large_table_is_split_on_rows_with_header_repeated(sample_doc):
    chunks = make_chunker(child_max_tokens=8, child_overlap_tokens=0).chunk(sample_doc)
    table_children = [
        c for c in chunks if c.chunk_type == ChunkType.CHILD and "<table>" in c.content
    ]
    assert len(table_children) >= 2
    for chunk in table_children:
        assert "<th>Item</th>" in chunk.content


def test_children_respect_max_tokens():
    long_text = " ".join(f"Sentence number {i} is here." for i in range(40))
    doc = ParsedDocument(
        source_path="a.pdf", title="T", collection="c", markdown=f"# T\n\n{long_text}"
    )
    chunks = make_chunker().chunk(doc)
    for child in (c for c in chunks if c.chunk_type == ChunkType.CHILD):
        assert word_counter(child.content) <= 15


def test_html_comments_are_removed(sample_doc):
    chunks = make_chunker().chunk(sample_doc)
    assert all("<!--" not in c.content for c in chunks)


def test_chunk_ids_are_stable_across_runs(sample_doc):
    first = [c.id for c in make_chunker().chunk(sample_doc)]
    second = [c.id for c in make_chunker().chunk(sample_doc)]
    assert first == second


def test_child_must_be_smaller_than_parent():
    with pytest.raises(ValueError):
        ParentChildChunker(parent_max_tokens=100, child_max_tokens=100, token_counter=word_counter)
