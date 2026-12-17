"""Hybrid retrieval on Azure AI Search.

One request runs keyword (BM25) search and vector search together, Azure merges them
with Reciprocal Rank Fusion, and the semantic ranker re-scores the top results.
Keyword search catches exact terms (policy names, codes); vector search catches
paraphrases. Together they miss less than either one alone.
"""

import logging

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import QueryType, VectorizedQuery
from langsmith import traceable

from rag_pipeline.config import AzureSearchSettings
from rag_pipeline.ingestion.indexer import SEMANTIC_CONFIG
from rag_pipeline.retrieval.models import ParentRecord, SearchHit

logger = logging.getLogger(__name__)

# The semantic ranker re-scores up to 50 results, so we give it 50 vector candidates.
VECTOR_CANDIDATES = 50


def _quote(value: str) -> str:
    """Escape a value for an OData string literal."""
    return value.replace("'", "''")


def build_child_filter(collections: list[str]) -> str:
    """Only child chunks are searched; optionally limited to the routed collections."""
    parts = ["chunk_type eq 'child'"]
    if collections:
        joined = ",".join(_quote(c) for c in collections)
        parts.append(f"search.in(collection, '{joined}', ',')")
    return " and ".join(parts)


def build_id_filter(ids: list[str]) -> str:
    joined = ",".join(_quote(i) for i in ids)
    return f"search.in(id, '{joined}', ',')"


class AzureSearchRetriever:
    def __init__(self, settings: AzureSearchSettings) -> None:
        self._client = SearchClient(
            endpoint=settings.endpoint,
            index_name=settings.index_name,
            credential=AzureKeyCredential(settings.api_key.get_secret_value()),
        )

    @traceable(run_type="retriever", name="azure_search_children")
    def search_children(
        self, query: str, vector: list[float], collections: list[str], top_k: int
    ) -> list[SearchHit]:
        results = self._client.search(
            search_text=query,
            vector_queries=[
                VectorizedQuery(
                    vector=vector,
                    k_nearest_neighbors=max(VECTOR_CANDIDATES, top_k),
                    fields="content_vector",
                )
            ],
            filter=build_child_filter(collections),
            query_type=QueryType.SEMANTIC,
            semantic_configuration_name=SEMANTIC_CONFIG,
            top=top_k,
            select=["id", "parent_id", "content"],
        )
        hits = [
            SearchHit(
                id=r["id"],
                parent_id=r["parent_id"],
                content=r["content"],
                score=r["@search.score"],
                reranker_score=r.get("@search.reranker_score"),
            )
            for r in results
        ]
        logger.info(
            "child search done",
            extra={"extra_fields": {"hits": len(hits), "collections": collections}},
        )
        return hits

    @traceable(run_type="retriever", name="azure_search_parents")
    def get_parents(self, parent_ids: list[str]) -> dict[str, ParentRecord]:
        if not parent_ids:
            return {}
        results = self._client.search(
            search_text="*",
            filter=build_id_filter(parent_ids),
            top=len(parent_ids),
            select=[
                "id",
                "content",
                "title",
                "section",
                "page_number",
                "collection",
                "source_path",
            ],
        )
        return {
            r["id"]: ParentRecord(**{k: r[k] for k in ParentRecord.model_fields}) for r in results
        }
