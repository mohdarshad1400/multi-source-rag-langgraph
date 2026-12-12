from pathlib import Path
from types import SimpleNamespace

from rag_pipeline.ingestion.parser import to_parsed_document


def test_title_comes_from_first_heading():
    result = SimpleNamespace(content="# Leave Policy 2024\n\nSome text", pages=[1, 2, 3])
    doc = to_parsed_document(result, Path("data/hr/leave.pdf"), "hr_policies")

    assert doc.title == "Leave Policy 2024"
    assert doc.page_count == 3
    assert doc.collection == "hr_policies"


def test_title_falls_back_to_file_name():
    result = SimpleNamespace(content="No heading here", pages=None)
    doc = to_parsed_document(result, Path("data/finance/q3_revenue-report.pdf"), "finance")

    assert doc.title == "q3 revenue report"
    assert doc.page_count == 0


def test_doc_id_is_stable_for_same_path():
    result = SimpleNamespace(content="text", pages=[])
    a = to_parsed_document(result, Path("data/a.pdf"), "c")
    b = to_parsed_document(result, Path("data/a.pdf"), "c")
    assert a.doc_id == b.doc_id
