from pathlib import Path

import pytest

from rag_pipeline.evaluation.dataset import DatasetError, load_cases

EXAMPLE_FILE = Path(__file__).parents[2] / "eval" / "questions.example.jsonl"


def write(tmp_path, text: str) -> Path:
    path = tmp_path / "cases.jsonl"
    path.write_text(text, encoding="utf-8")
    return path


def test_example_file_in_repo_is_valid():
    cases = load_cases(EXAMPLE_FILE)
    assert len(cases) >= 5
    assert any(not c.answerable for c in cases)


def test_skips_blank_and_comment_lines(tmp_path):
    path = write(tmp_path, '// comment\n\n{"id": "a", "question": "q?"}\n')
    cases = load_cases(path)
    assert [c.id for c in cases] == ["a"]
    assert cases[0].answerable is True


def test_bad_json_reports_line_number(tmp_path):
    path = write(tmp_path, '{"id": "a", "question": "q?"}\n{not json}\n')
    with pytest.raises(DatasetError, match=r"cases.jsonl:2"):
        load_cases(path)


def test_missing_question_is_rejected(tmp_path):
    path = write(tmp_path, '{"id": "a"}\n')
    with pytest.raises(DatasetError, match=r":1: invalid case"):
        load_cases(path)


def test_duplicate_ids_are_rejected(tmp_path):
    path = write(tmp_path, '{"id": "a", "question": "q1"}\n{"id": "a", "question": "q2"}\n')
    with pytest.raises(DatasetError, match="duplicate case id 'a'"):
        load_cases(path)


def test_empty_file_is_rejected(tmp_path):
    with pytest.raises(DatasetError, match="no cases found"):
        load_cases(write(tmp_path, "// only a comment\n"))
