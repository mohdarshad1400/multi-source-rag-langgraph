from rag_pipeline.agents.control import NOT_FOUND_ANSWER
from rag_pipeline.agents.generation import GenerationAgent, GenerationOutput
from rag_pipeline.agents.graph import build_graph
from rag_pipeline.agents.query_rewrite import QueryRewriteAgent, RewriteOutput
from rag_pipeline.agents.retrieval import RetrievalAgent
from rag_pipeline.agents.verification import ClaimCheck, VerificationAgent, VerificationOutput
from rag_pipeline.retrieval.models import SearchHit
from tests.agents.fakes import (
    COLLECTIONS,
    FakeEmbedder,
    FakeRetriever,
    SequenceLLM,
    parent,
)

REWRITE = RewriteOutput(rewritten_query="annual leave entitlement", collections=["hr_policies"])
ANSWER = GenerationOutput(answer="You get 24 days [1].", answerable=True, cited_sources=[1])
SUPPORTED = VerificationOutput(claims=[ClaimCheck(claim="24 days", supported=True, source=1)])
UNSUPPORTED = VerificationOutput(
    claims=[ClaimCheck(claim="24 days", supported=False)], missing_info="leave count"
)


def make_graph(rewrite_llm, generation_llm, verification_llm, max_retries=2):
    retriever = FakeRetriever(
        [SearchHit(id="p1-c0", parent_id="p1", content="24 days", score=0.9)],
        {"p1": parent("p1")},
    )
    graph = build_graph(
        QueryRewriteAgent(rewrite_llm, COLLECTIONS),
        RetrievalAgent(retriever, FakeEmbedder()),
        GenerationAgent(generation_llm),
        VerificationAgent(verification_llm, min_confidence=0.7),
        max_retries=max_retries,
    )
    return graph, retriever


def test_grounded_answer_on_first_try():
    rewrite = SequenceLLM(REWRITE)
    graph, _ = make_graph(rewrite, SequenceLLM(ANSWER), SequenceLLM(SUPPORTED))

    state = graph.invoke({"question": "how many leaves?"})

    assert state["answer"] == "You get 24 days [1]."
    assert state["grounded"] is True
    assert state["confidence"] == 1.0
    assert state["sources"][0].title == "Employee Handbook"
    assert state.get("retry_count", 0) == 0
    assert len(rewrite.calls) == 1


def test_retries_with_feedback_then_succeeds():
    rewrite = SequenceLLM(
        REWRITE, RewriteOutput(rewritten_query="paid leave days", collections=["hr_policies"])
    )
    graph, retriever = make_graph(rewrite, SequenceLLM(ANSWER), SequenceLLM(UNSUPPORTED, SUPPORTED))

    state = graph.invoke({"question": "how many leaves?"})

    assert state["grounded"] is True
    assert state["retry_count"] == 1
    assert len(rewrite.calls) == 2
    # the second rewrite saw why the first attempt failed
    assert "leave count" in rewrite.last_system_prompt
    assert [c["query"] for c in retriever.search_calls] == [
        "annual leave entitlement",
        "paid leave days",
    ]


def test_returns_fallback_after_max_retries():
    rewrite = SequenceLLM(REWRITE)
    graph, _ = make_graph(rewrite, SequenceLLM(ANSWER), SequenceLLM(UNSUPPORTED), max_retries=2)

    state = graph.invoke({"question": "how many leaves?"})

    assert state["answer"] == NOT_FOUND_ANSWER
    assert state["grounded"] is False
    assert state["retry_count"] == 2
    assert len(rewrite.calls) == 3  # first try + 2 retries
    assert state["sources"] == []


def test_verification_outage_returns_fallback_without_retry():
    rewrite = SequenceLLM(REWRITE)
    graph, _ = make_graph(rewrite, SequenceLLM(ANSWER), SequenceLLM(TimeoutError("down")))

    state = graph.invoke({"question": "how many leaves?"})

    assert state["answer"] == NOT_FOUND_ANSWER
    assert state["verification_error"] is True
    assert len(rewrite.calls) == 1


def test_max_retries_three_stays_within_recursion_limit():
    graph, _ = make_graph(
        SequenceLLM(REWRITE), SequenceLLM(ANSWER), SequenceLLM(UNSUPPORTED), max_retries=3
    )
    state = graph.invoke({"question": "q"})
    assert state["retry_count"] == 3


def test_graph_has_expected_nodes():
    graph, _ = make_graph(SequenceLLM(REWRITE), SequenceLLM(ANSWER), SequenceLLM(SUPPORTED))
    nodes = set(graph.get_graph().nodes)
    assert {
        "query_rewrite",
        "retrieval",
        "generation",
        "verification",
        "prepare_retry",
        "finalize",
    } <= nodes


def test_default_graph_builds_with_azure_settings(monkeypatch):
    """Catches wiring mistakes in build_default_graph. Builds clients only; no network calls."""
    from rag_pipeline.agents.graph import build_default_graph
    from rag_pipeline.config import Settings

    monkeypatch.setenv("AZURE_OPENAI__ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI__API_KEY", "dummy")
    monkeypatch.setenv("AZURE_SEARCH__ENDPOINT", "https://example.search.windows.net")
    monkeypatch.setenv("AZURE_SEARCH__API_KEY", "dummy")

    graph = build_default_graph(Settings(_env_file=None))

    assert {"generation", "verification", "finalize"} <= set(graph.get_graph().nodes)
