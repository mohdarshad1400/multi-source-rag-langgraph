"""FastAPI dependencies. Tests replace these with mocks via app.dependency_overrides."""

from functools import lru_cache

from fastapi import Request
from langgraph.graph.state import CompiledStateGraph

from rag_pipeline.config import get_settings
from rag_pipeline.storage.query_logs import QueryLogStore


@lru_cache
def get_graph() -> CompiledStateGraph:
    """Build the graph once, on the first query, so /health works without Azure settings."""
    from rag_pipeline.agents.graph import build_default_graph

    return build_default_graph(get_settings())


def get_query_log_store(request: Request) -> QueryLogStore:
    return request.app.state.query_log_store
