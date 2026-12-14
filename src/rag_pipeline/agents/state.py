"""Shared state passed between graph nodes.

Each node returns only the keys it changes; LangGraph merges them into the state.
"""

from typing import TypedDict

from rag_pipeline.retrieval.models import RetrievedDocument, SourceRef


class RAGState(TypedDict, total=False):
    # input
    question: str

    # set by the query rewrite agent
    rewritten_query: str
    collections: list[str]

    # set by the retrieval agent
    documents: list[RetrievedDocument]

    # set by the generation agent
    answer: str
    answerable: bool
    cited_sources: list[int]  # 1-based positions in `documents`

    # set by the verification agent
    confidence: float
    grounded: bool
    unsupported_claims: list[str]
    verification_error: bool

    # retry loop: verification sets feedback when an answer is not grounded,
    # and the rewrite agent uses it to try a different query
    retry_count: int
    feedback: str

    # set by the finalize node
    sources: list[SourceRef]
