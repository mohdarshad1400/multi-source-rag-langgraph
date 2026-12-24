from rag_pipeline.agents.control import (
    NOT_FOUND_ANSWER,
    finalize,
    prepare_retry,
    route_after_verification,
)
from tests.agents.mocks import document


def test_grounded_goes_to_finalize():
    assert route_after_verification({"grounded": True}, max_retries=2) == "finalize"


def test_not_grounded_with_retries_left_goes_to_retry():
    state = {"grounded": False, "retry_count": 1}
    assert route_after_verification(state, max_retries=2) == "retry"


def test_not_grounded_without_retries_left_goes_to_finalize():
    state = {"grounded": False, "retry_count": 2}
    assert route_after_verification(state, max_retries=2) == "finalize"


def test_verification_error_does_not_retry():
    state = {"grounded": False, "verification_error": True, "retry_count": 0}
    assert route_after_verification(state, max_retries=2) == "finalize"


def test_zero_max_retries_never_retries():
    assert route_after_verification({"grounded": False}, max_retries=0) == "finalize"


def test_prepare_retry_increments_count():
    assert prepare_retry({}) == {"retry_count": 1}
    assert prepare_retry({"retry_count": 1}) == {"retry_count": 2}


def test_finalize_keeps_grounded_answer_and_builds_sources():
    docs = [document("p1", "a", page=3), document("p2", "b", page=7)]
    result = finalize({"grounded": True, "documents": docs, "cited_sources": [2]})
    assert "answer" not in result  # the generated answer stays as is
    assert [s.page_number for s in result["sources"]] == [7]


def test_finalize_replaces_ungrounded_answer():
    result = finalize({"grounded": False, "answer": "made up", "documents": []})
    assert result == {"answer": NOT_FOUND_ANSWER, "sources": []}
