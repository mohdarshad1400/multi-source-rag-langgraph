import json
from datetime import UTC, datetime

from rag_pipeline.evaluation.dataset import EvalCase
from rag_pipeline.evaluation.runner import render_report, run_eval, write_outputs
from rag_pipeline.retrieval.models import SourceRef

SOURCE = SourceRef(
    title="Employee Handbook", section="Leave", page_number=3, source_path="data/hr/handbook.pdf"
)


class MockGraph:
    def __init__(self, fail_on: set[str] | None = None):
        self.fail_on = fail_on or set()
        self.configs: list[dict] = []

    def invoke(self, inputs, config=None):
        self.configs.append(config)
        if inputs["question"] in self.fail_on:
            raise TimeoutError("azure timeout")
        return {
            "answer": "You get 24 days [1].",
            "collections": ["hr_policies"],
            "sources": [SOURCE],
            "grounded": True,
            "confidence": 1.0,
            "retry_count": 0,
        }


CASES = [
    EvalCase(
        id="hr-001",
        question="leave days?",
        expected_collection="hr_policies",
        expected_sources=["handbook.pdf"],
        must_include=["24"],
    ),
    EvalCase(id="hr-002", question="broken question"),
]


def test_run_eval_scores_cases_and_continues_after_a_failure():
    graph = MockGraph(fail_on={"broken question"})
    results, summary = run_eval(graph, CASES)

    assert [r.case_id for r in results] == ["hr-001", "hr-002"]
    assert results[0].source_files == ["data/hr/handbook.pdf"]
    assert results[1].error == "TimeoutError"
    assert summary.errors == 1
    assert summary.routing_accuracy == 1.0
    assert summary.source_hit_rate == 1.0
    assert summary.must_include_rate == 1.0


def test_each_case_is_tagged_for_langsmith():
    graph = MockGraph()
    run_eval(graph, CASES[:1])
    assert graph.configs[0]["run_name"] == "rag-eval"
    assert graph.configs[0]["metadata"] == {"case_id": "hr-001"}


def test_report_shows_percentages_and_na():
    _, summary = run_eval(MockGraph(), CASES[:1])
    report = render_report(
        summary, "eval/questions.jsonl", datetime(2026, 1, 5, 10, 30, tzinfo=UTC)
    )

    assert "| Routing accuracy | 100.0% |" in report
    assert "| Correct refusal rate | n/a |" in report  # no unanswerable cases in this run
    assert "2026-01-05 10:30 UTC" in report


def test_write_outputs_creates_run_folder(tmp_path):
    results, summary = run_eval(MockGraph(), CASES[:1])
    run_dir = write_outputs(
        tmp_path, results, summary, "cases.jsonl", run_at=datetime(2026, 1, 5, tzinfo=UTC)
    )

    assert run_dir.name == "20260105-000000"
    lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["case_id"] == "hr-001"
    assert json.loads((run_dir / "summary.json").read_text())["total_cases"] == 1
    assert (run_dir / "report.md").read_text().startswith("# Evaluation report")
