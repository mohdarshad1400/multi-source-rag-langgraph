import pytest

from rag_pipeline.evaluation.dataset import EvalCase
from rag_pipeline.evaluation.metrics import CaseResult, file_name, percentile, summarize


def case(cid, answerable=True, collection=None, sources=(), must=()):
    return EvalCase(
        id=cid,
        question=f"question {cid}",
        answerable=answerable,
        expected_collection=collection,
        expected_sources=list(sources),
        must_include=list(must),
    )


def result(cid, **kwargs):
    return CaseResult(case_id=cid, **kwargs)


def test_file_name_ignores_folders_and_slash_style():
    assert file_name("data/hr/handbook.pdf") == "handbook.pdf"
    assert file_name("data\\hr\\handbook.pdf") == "handbook.pdf"


@pytest.mark.parametrize(
    ("values", "pct", "expected"),
    [([], 50, None), ([100], 95, 100), ([1, 2, 3, 4], 50, 2), (list(range(1, 21)), 95, 19)],
)
def test_percentile_nearest_rank(values, pct, expected):
    assert percentile(values, pct) == expected


def test_routing_and_source_hits():
    cases = [
        case("a", collection="hr", sources=["handbook.pdf"]),
        case("b", collection="finance", sources=["q3.pdf"]),
    ]
    results = [
        result("a", collections=["hr"], source_files=["data/hr/handbook.pdf"], grounded=True),
        result("b", collections=["hr"], source_files=["data/hr/handbook.pdf"], grounded=True),
    ]
    summary = summarize(cases, results)
    assert summary.routing_accuracy == 0.5
    assert summary.source_hit_rate == 0.5


def test_grounded_rate_counts_only_answerable_cases():
    cases = [case("a"), case("b"), case("neg", answerable=False)]
    results = [
        result("a", grounded=True, confidence=1.0),
        result("b", grounded=False, confidence=0.4),
        result("neg", grounded=False),
    ]
    summary = summarize(cases, results)
    assert summary.grounded_rate == 0.5
    assert summary.avg_confidence == 0.7
    assert summary.correct_refusal_rate == 1.0


def test_answering_an_unanswerable_question_is_not_a_correct_refusal():
    summary = summarize([case("neg", answerable=False)], [result("neg", grounded=True)])
    assert summary.correct_refusal_rate == 0.0


def test_must_include_needs_grounded_answer_with_all_terms():
    cases = [case("a", must=["24", "days"]), case("b", must=["24"]), case("c", must=["24"])]
    results = [
        result("a", answer="You get 24 Days [1].", grounded=True),  # case-insensitive match
        result("b", answer="You get 20 days.", grounded=True),  # wrong fact
        result("c", answer="24 days", grounded=False),  # right words but not verified
    ]
    assert summarize(cases, results).must_include_rate == pytest.approx(0.333)


def test_errors_are_counted_and_left_out_of_rates():
    cases = [case("a"), case("b")]
    results = [result("a", grounded=True, latency_ms=900), result("b", error="TimeoutError")]
    summary = summarize(cases, results)
    assert summary.errors == 1
    assert summary.grounded_rate == 1.0
    assert summary.latency_p50_ms == 900


def test_metrics_without_data_are_none_not_zero():
    summary = summarize([case("a")], [result("a", grounded=True)])
    assert summary.routing_accuracy is None
    assert summary.source_hit_rate is None
    assert summary.correct_refusal_rate is None
