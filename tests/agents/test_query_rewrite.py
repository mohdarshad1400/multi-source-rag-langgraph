import pytest

from rag_pipeline.agents.query_rewrite import QueryRewriteAgent, RewriteOutput
from tests.agents.mocks import COLLECTIONS, MockStructuredLLM


def run(llm, **state):
    agent = QueryRewriteAgent(llm, COLLECTIONS)
    return agent({"question": "how many leaves do i get?", **state})


def test_returns_rewritten_query_and_routed_collections():
    llm = MockStructuredLLM(
        RewriteOutput(
            rewritten_query="annual paid leave days per year", collections=["hr_policies"]
        )
    )
    result = run(llm)
    assert result == {
        "rewritten_query": "annual paid leave days per year",
        "collections": ["hr_policies"],
    }


def test_unknown_collections_are_dropped():
    llm = MockStructuredLLM(
        RewriteOutput(rewritten_query="q", collections=["hr_policies", "made_up", "hr_policies"])
    )
    assert run(llm)["collections"] == ["hr_policies"]


def test_falls_back_to_all_collections_when_none_are_valid():
    llm = MockStructuredLLM(RewriteOutput(rewritten_query="q", collections=["made_up"]))
    assert run(llm)["collections"] == list(COLLECTIONS)


def test_falls_back_to_original_question_when_llm_fails():
    llm = MockStructuredLLM(error=TimeoutError("azure timeout"))
    result = run(llm)
    assert result["rewritten_query"] == "how many leaves do i get?"
    assert result["collections"] == list(COLLECTIONS)


def test_empty_rewrite_keeps_original_question():
    llm = MockStructuredLLM(RewriteOutput(rewritten_query="  ", collections=["hr_policies"]))
    assert run(llm)["rewritten_query"] == "how many leaves do i get?"


def test_prompt_lists_collection_descriptions():
    llm = MockStructuredLLM(RewriteOutput(rewritten_query="q", collections=["hr_policies"]))
    run(llm)
    assert "- finance_reports: Quarterly and annual results" in llm.last_system_prompt


def test_first_attempt_has_no_retry_section():
    llm = MockStructuredLLM(RewriteOutput(rewritten_query="q", collections=["hr_policies"]))
    run(llm)
    assert "previous search" not in llm.last_system_prompt.lower()


def test_retry_prompt_includes_feedback_and_previous_query():
    llm = MockStructuredLLM(RewriteOutput(rewritten_query="q2", collections=["hr_policies"]))
    run(llm, rewritten_query="leave days", feedback="No document mentions carry-forward rules")
    prompt = llm.last_system_prompt
    assert "Previous query: leave days" in prompt
    assert "carry-forward rules" in prompt


def test_requires_at_least_one_collection():
    with pytest.raises(ValueError):
        QueryRewriteAgent(MockStructuredLLM(), {})
