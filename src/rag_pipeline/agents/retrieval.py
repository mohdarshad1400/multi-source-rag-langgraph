"""Retrieval agent: searches child chunks, then returns their parent chunks.

Small children give precise matches; their larger parents give the generation
agent enough context to answer.
"""

import logging
from typing import Protocol

from rag_pipeline.agents.state import RAGState
from rag_pipeline.retrieval.models import ParentRecord, RetrievedDocument, SearchHit

logger = logging.getLogger(__name__)


class Retriever(Protocol):
    def search_children(
        self, query: str, vector: list[float], collections: list[str], top_k: int
    ) -> list[SearchHit]: ...

    def get_parents(self, parent_ids: list[str]) -> dict[str, ParentRecord]: ...


class QueryEmbedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class RetrievalAgent:
    def __init__(
        self,
        retriever: Retriever,
        embedder: QueryEmbedder,
        top_k: int = 8,
        max_parents: int = 4,
    ) -> None:
        self._retriever = retriever
        self._embedder = embedder
        self._top_k = top_k
        self._max_parents = max_parents

    def __call__(self, state: RAGState) -> dict:
        query = state.get("rewritten_query") or state["question"]
        collections = state.get("collections", [])

        vector = self._embedder.embed([query])[0]
        hits = self._retriever.search_children(query, vector, collections, self._top_k)

        # Several children can share one parent. Keep each parent once, at the
        # position of its best-scoring child.
        best_hit: dict[str, SearchHit] = {}
        for hit in sorted(hits, key=lambda h: h.relevance, reverse=True):
            best_hit.setdefault(hit.parent_id, hit)
        parent_ids = list(best_hit)[: self._max_parents]

        parents = self._retriever.get_parents(parent_ids)
        documents = [
            self._to_document(parents[pid], best_hit[pid]) for pid in parent_ids if pid in parents
        ]

        missing = set(parent_ids) - set(parents)
        if missing:
            logger.warning(
                "parent chunks not found", extra={"extra_fields": {"ids": sorted(missing)}}
            )
        logger.info(
            "retrieval done",
            extra={"extra_fields": {"child_hits": len(hits), "documents": len(documents)}},
        )
        return {"documents": documents}

    @staticmethod
    def _to_document(parent: ParentRecord, hit: SearchHit) -> RetrievedDocument:
        return RetrievedDocument(
            parent_id=parent.id,
            content=parent.content,
            title=parent.title,
            section=parent.section,
            page_number=parent.page_number,
            collection=parent.collection,
            source_path=parent.source_path,
            relevance=hit.relevance,
            matched_text=hit.content,
        )
