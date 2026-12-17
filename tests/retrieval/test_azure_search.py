from pydantic import SecretStr

from rag_pipeline.config import AzureSearchSettings
from rag_pipeline.retrieval.azure_search import (
    VECTOR_CANDIDATES,
    AzureSearchRetriever,
    build_child_filter,
    build_id_filter,
)


class FakeSearchClient:
    def __init__(self, results):
        self.results = results
        self.calls: list[dict] = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.results)


def make_retriever(results) -> tuple[AzureSearchRetriever, FakeSearchClient]:
    settings = AzureSearchSettings(
        endpoint="https://example.search.windows.net", api_key=SecretStr("key")
    )
    retriever = AzureSearchRetriever(settings)
    fake = FakeSearchClient(results)
    retriever._client = fake
    return retriever, fake


def test_child_filter_without_collections():
    assert build_child_filter([]) == "chunk_type eq 'child'"


def test_child_filter_with_collections():
    assert build_child_filter(["hr_policies", "finance_reports"]) == (
        "chunk_type eq 'child' and search.in(collection, 'hr_policies,finance_reports', ',')"
    )


def test_filters_escape_single_quotes():
    assert build_id_filter(["a'b"]) == "search.in(id, 'a''b', ',')"


def test_search_children_sends_hybrid_semantic_query():
    retriever, fake = make_retriever(
        [
            {
                "id": "p1-c0",
                "parent_id": "p1",
                "content": "24 days",
                "@search.score": 0.03,
                "@search.reranker_score": 3.2,
            }
        ]
    )

    hits = retriever.search_children("leave days", [0.1, 0.2], ["hr_policies"], top_k=8)

    call = fake.calls[0]
    assert call["search_text"] == "leave days"
    assert call["query_type"] == "semantic"
    assert call["top"] == 8
    assert "search.in(collection, 'hr_policies'" in call["filter"]
    vector_query = call["vector_queries"][0]
    assert vector_query.fields == "content_vector"
    assert vector_query.k_nearest_neighbors == VECTOR_CANDIDATES
    assert hits[0].relevance == 3.2


def test_get_parents_returns_records_by_id():
    retriever, fake = make_retriever(
        [
            {
                "id": "p1",
                "content": "parent",
                "title": "Handbook",
                "section": "Leave",
                "page_number": 2,
                "collection": "hr_policies",
                "source_path": "data/hr/h.pdf",
            }
        ]
    )

    parents = retriever.get_parents(["p1"])

    assert parents["p1"].title == "Handbook"
    assert fake.calls[0]["filter"] == "search.in(id, 'p1', ',')"


def test_get_parents_with_no_ids_skips_search():
    retriever, fake = make_retriever([])
    assert retriever.get_parents([]) == {}
    assert fake.calls == []
