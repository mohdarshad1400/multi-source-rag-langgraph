import pytest

from rag_pipeline.agents.context import format_context
from rag_pipeline.agents.generation import NO_DOCUMENTS_ANSWER, GenerationAgent, GenerationOutput
from tests.agents.fakes import SequenceLLM, document

DOCS = [
    document("p1", "Employees get 24 days of paid leave per year.", page=3),
    document("p2", "Up to 10 unused days can be carried forward.", page=4),
]


def test_context_numbers_sources_with_page():
    context = format_context(DOCS)
    assert context.startswith("[1] Employee Handbook | Leave Policy (page 3)")
    assert "[2] Employee Handbook | Leave Policy (page 4)" in context


def test_returns_answer_and_valid_citations():
    llm = SequenceLLM(
        GenerationOutput(answer="You get 24 days [1].", answerable=True, cited_sources=[1, 1])
    )
    result = GenerationAgent(llm)({"question": "leave days?", "documents": DOCS})
    assert result == {"answer": "You get 24 days [1].", "answerable": True, "cited_sources": [1]}


def test_drops_citations_that_point_to_no_source():
    llm = SequenceLLM(GenerationOutput(answer="x", answerable=True, cited_sources=[0, 2, 7]))
    result = GenerationAgent(llm)({"question": "q", "documents": DOCS})
    assert result["cited_sources"] == [2]


def test_prompt_contains_sources_and_question():
    llm = SequenceLLM(GenerationOutput(answer="x", answerable=True, cited_sources=[]))
    GenerationAgent(llm)({"question": "how many leave days?", "documents": DOCS})
    assert "24 days of paid leave" in llm.last_system_prompt
    assert llm.last_user_message == "how many leave days?"


def test_no_documents_skips_llm():
    llm = SequenceLLM()
    result = GenerationAgent(llm)({"question": "q", "documents": []})
    assert result == {"answer": NO_DOCUMENTS_ANSWER, "answerable": False, "cited_sources": []}
    assert llm.calls == []


def test_llm_failure_is_raised():
    llm = SequenceLLM(TimeoutError("azure timeout"))
    with pytest.raises(TimeoutError):
        GenerationAgent(llm)({"question": "q", "documents": DOCS})
