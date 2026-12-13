from rag_pipeline.agents.retrieval import RetrievalAgent
from rag_pipeline.retrieval.models import SearchHit
from tests.agents.fakes import FakeEmbedder, FakeRetriever, parent


def hit(cid: str, pid: str, score: float, reranker: float | None = None) -> SearchHit:
    return SearchHit(
        id=cid, parent_id=pid, content=f"child {cid}", score=score, reranker_score=reranker
    )


def test_parents_are_deduplicated_and_ordered_by_best_child():
    hits = [
        hit("p1-c0", "p1", 0.02, reranker=2.1),
        hit("p2-c0", "p2", 0.03, reranker=3.5),
        hit("p1-c1", "p1", 0.01, reranker=1.0),
    ]
    retriever = FakeRetriever(hits, {"p1": parent("p1"), "p2": parent("p2")})
    agent = RetrievalAgent(retriever, FakeEmbedder())

    docs = agent({"question": "q"})["documents"]

    assert [d.parent_id for d in docs] == ["p2", "p1"]
    assert docs[1].matched_text == "child p1-c0"
    assert docs[0].relevance == 3.5


def test_max_parents_limits_documents():
    hits = [hit(f"p{i}-c0", f"p{i}", 1.0 - i / 10) for i in range(6)]
    parents = {f"p{i}": parent(f"p{i}") for i in range(6)}
    agent = RetrievalAgent(FakeRetriever(hits, parents), FakeEmbedder(), max_parents=3)

    docs = agent({"question": "q"})["documents"]

    assert [d.parent_id for d in docs] == ["p0", "p1", "p2"]


def test_uses_rewritten_query_and_routed_collections():
    retriever = FakeRetriever([], {})
    embedder = FakeEmbedder()
    agent = RetrievalAgent(retriever, embedder, top_k=5)

    agent(
        {"question": "original", "rewritten_query": "better query", "collections": ["hr_policies"]}
    )

    assert embedder.inputs == ["better query"]
    assert retriever.search_calls == [
        {"query": "better query", "collections": ["hr_policies"], "top_k": 5}
    ]


def test_falls_back_to_question_without_rewrite():
    embedder = FakeEmbedder()
    RetrievalAgent(FakeRetriever([], {}), embedder)({"question": "original"})
    assert embedder.inputs == ["original"]


def test_missing_parent_is_skipped():
    hits = [hit("p1-c0", "p1", 0.9), hit("p2-c0", "p2", 0.8)]
    agent = RetrievalAgent(FakeRetriever(hits, {"p2": parent("p2")}), FakeEmbedder())

    docs = agent({"question": "q"})["documents"]

    assert [d.parent_id for d in docs] == ["p2"]


def test_no_hits_returns_empty_documents():
    agent = RetrievalAgent(FakeRetriever([], {}), FakeEmbedder())
    assert agent({"question": "q"}) == {"documents": []}


def test_citation_format():
    hits = [hit("p1-c0", "p1", 0.9)]
    agent = RetrievalAgent(FakeRetriever(hits, {"p1": parent("p1")}), FakeEmbedder())
    doc = agent({"question": "q"})["documents"][0]
    assert doc.citation == "Employee Handbook, p.3"
