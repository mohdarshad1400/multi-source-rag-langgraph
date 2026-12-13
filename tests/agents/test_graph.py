from rag_pipeline.agents.graph import build_graph
from rag_pipeline.agents.query_rewrite import QueryRewriteAgent, RewriteOutput
from rag_pipeline.agents.retrieval import RetrievalAgent
from rag_pipeline.retrieval.models import SearchHit
from tests.agents.fakes import COLLECTIONS, FakeEmbedder, FakeRetriever, FakeStructuredLLM, parent


def test_graph_runs_rewrite_then_retrieval():
    llm = FakeStructuredLLM(
        RewriteOutput(rewritten_query="annual leave entitlement", collections=["hr_policies"])
    )
    retriever = FakeRetriever(
        [SearchHit(id="p1-c0", parent_id="p1", content="24 days", score=0.9)],
        {"p1": parent("p1")},
    )
    graph = build_graph(
        QueryRewriteAgent(llm, COLLECTIONS),
        RetrievalAgent(retriever, FakeEmbedder()),
    )

    state = graph.invoke({"question": "how many leaves?"})

    assert state["question"] == "how many leaves?"
    assert state["rewritten_query"] == "annual leave entitlement"
    assert state["collections"] == ["hr_policies"]
    assert [d.parent_id for d in state["documents"]] == ["p1"]
    # retrieval saw the rewritten query, so the nodes ran in order
    assert retriever.search_calls[0]["query"] == "annual leave entitlement"


def test_graph_has_expected_nodes():
    graph = build_graph(
        QueryRewriteAgent(FakeStructuredLLM(), COLLECTIONS),
        RetrievalAgent(FakeRetriever([], {}), FakeEmbedder()),
    )
    nodes = set(graph.get_graph().nodes)
    assert {"query_rewrite", "retrieval"} <= nodes


def test_default_graph_builds_with_azure_settings(monkeypatch):
    """Catches wiring mistakes in build_default_graph. Builds clients only; no network calls."""
    from rag_pipeline.agents.graph import build_default_graph
    from rag_pipeline.config import Settings

    monkeypatch.setenv("AZURE_OPENAI__ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI__API_KEY", "dummy")
    monkeypatch.setenv("AZURE_SEARCH__ENDPOINT", "https://example.search.windows.net")
    monkeypatch.setenv("AZURE_SEARCH__API_KEY", "dummy")

    graph = build_default_graph(Settings(_env_file=None))

    assert {"query_rewrite", "retrieval"} <= set(graph.get_graph().nodes)
