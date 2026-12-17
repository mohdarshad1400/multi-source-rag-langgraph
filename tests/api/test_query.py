import pytest
from fastapi.testclient import TestClient

from rag_pipeline.api.dependencies import get_graph, get_query_log_store
from rag_pipeline.api.main import create_app
from rag_pipeline.retrieval.models import SourceRef

GROUNDED_STATE = {
    "question": "How many leave days do I get?",
    "rewritten_query": "annual paid leave entitlement",
    "collections": ["hr_policies"],
    "answer": "You get 24 days of paid leave per year [1].",
    "grounded": True,
    "confidence": 1.0,
    "retry_count": 0,
    "sources": [
        SourceRef(
            title="Employee Handbook",
            section="Leave Policy",
            page_number=3,
            source_path="data/hr/handbook.pdf",
        )
    ],
}


class FakeGraph:
    def __init__(self, state: dict | None = None, error: Exception | None = None):
        self.state = state
        self.error = error
        self.calls: list[tuple[dict, dict]] = []

    def invoke(self, inputs, config=None):
        self.calls.append((inputs, config))
        if self.error:
            raise self.error
        return self.state


class FakeStore:
    def __init__(self) -> None:
        self.entries = []

    def save(self, entry) -> None:
        self.entries.append(entry)

    def close(self) -> None:
        pass


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


def make_client(graph: FakeGraph, store: FakeStore) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_graph] = lambda: graph
    app.dependency_overrides[get_query_log_store] = lambda: store
    return TestClient(app)


def test_returns_grounded_answer_with_sources(store):
    with make_client(FakeGraph(GROUNDED_STATE), store) as client:
        response = client.post("/query", json={"question": "How many leave days do I get?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("You get 24 days")
    assert body["grounded"] is True
    assert body["confidence"] == 1.0
    assert body["sources"][0]["page_number"] == 3
    assert body["collections"] == ["hr_policies"]
    assert body["retries"] == 0
    assert body["latency_ms"] >= 0


def test_request_id_matches_header_and_trace_metadata(store):
    graph = FakeGraph(GROUNDED_STATE)
    with make_client(graph, store) as client:
        response = client.post(
            "/query", json={"question": "leave days?"}, headers={"x-request-id": "req-123"}
        )

    assert response.json()["request_id"] == "req-123"
    _, config = graph.calls[0]
    assert config["run_name"] == "rag-query"
    assert config["metadata"] == {"request_id": "req-123"}


def test_question_is_stripped_before_graph(store):
    graph = FakeGraph(GROUNDED_STATE)
    with make_client(graph, store) as client:
        client.post("/query", json={"question": "   leave days?  "})
    assert graph.calls[0][0] == {"question": "leave days?"}


def test_successful_query_is_logged(store):
    with make_client(FakeGraph(GROUNDED_STATE), store) as client:
        client.post("/query", json={"question": "How many leave days do I get?"})

    assert len(store.entries) == 1
    entry = store.entries[0]
    assert entry.question == "How many leave days do I get?"
    assert entry.grounded is True
    assert entry.sources[0]["title"] == "Employee Handbook"
    assert entry.error is None


def test_ungrounded_fallback_is_still_200(store):
    state = {**GROUNDED_STATE, "answer": "I could not find...", "grounded": False}
    state.update(confidence=0.0, retry_count=2, sources=[])
    with make_client(FakeGraph(state), store) as client:
        response = client.post("/query", json={"question": "Who won the 1983 World Cup?"})

    assert response.status_code == 200
    assert response.json()["grounded"] is False
    assert response.json()["retries"] == 2


def test_graph_failure_returns_503_and_is_logged(store):
    graph = FakeGraph(error=TimeoutError("azure openai timeout"))
    with make_client(graph, store) as client:
        response = client.post("/query", json={"question": "leave days?"})

    assert response.status_code == 503
    assert "temporarily unavailable" in response.json()["detail"]
    assert store.entries[0].error == "TimeoutError"
    assert "azure" not in response.text.lower()  # internal errors are not leaked


@pytest.mark.parametrize("question", ["", "  ", "hi", "x" * 2001])
def test_invalid_questions_are_rejected(store, question):
    graph = FakeGraph(GROUNDED_STATE)
    with make_client(graph, store) as client:
        response = client.post("/query", json={"question": question})
    assert response.status_code == 422
    assert graph.calls == []
