"""Small control nodes and the routing rule for the retry loop."""

import logging
from typing import Literal

from rag_pipeline.agents.state import RAGState

logger = logging.getLogger(__name__)

NOT_FOUND_ANSWER = (
    "I could not find a reliable answer to this in the available documents. "
    "Please rephrase the question or check with the document owner."
)


def route_after_verification(state: RAGState, max_retries: int) -> Literal["retry", "finalize"]:
    """Retry only when the answer is not grounded, retries are left, and the
    verifier itself did not fail (retrying would not fix an outage)."""
    if state.get("grounded"):
        return "finalize"
    if state.get("verification_error"):
        return "finalize"
    if state.get("retry_count", 0) < max_retries:
        return "retry"
    return "finalize"


def prepare_retry(state: RAGState) -> dict:
    """Count the retry. Done in a node because routing functions must not change state."""
    count = state.get("retry_count", 0) + 1
    logger.info(
        "retrying with new query",
        extra={"extra_fields": {"retry": count, "feedback": state.get("feedback", "")}},
    )
    return {"retry_count": count}


def finalize(state: RAGState) -> dict:
    """Return the answer only if it passed verification; otherwise a safe fallback."""
    if not state.get("grounded"):
        logger.warning(
            "returning fallback answer",
            extra={
                "extra_fields": {
                    "confidence": state.get("confidence", 0.0),
                    "retries": state.get("retry_count", 0),
                    "verification_error": state.get("verification_error", False),
                }
            },
        )
        return {"answer": NOT_FOUND_ANSWER, "sources": []}

    documents = state.get("documents", [])
    sources = [documents[n - 1].to_source() for n in state.get("cited_sources", [])]
    return {"sources": sources}
