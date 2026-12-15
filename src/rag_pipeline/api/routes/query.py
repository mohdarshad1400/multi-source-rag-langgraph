import logging
import time
import uuid
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from langgraph.graph.state import CompiledStateGraph

from rag_pipeline.api.dependencies import get_graph, get_query_log_store
from rag_pipeline.api.schemas import QueryRequest, QueryResponse
from rag_pipeline.config import Settings, get_settings
from rag_pipeline.core.logging import request_id_var
from rag_pipeline.core.tracing import graph_run_config
from rag_pipeline.storage.query_logs import QueryLogEntry, QueryLogStore

logger = logging.getLogger(__name__)

router = APIRouter(tags=["query"])


# A plain `def` (not `async def`): the graph makes blocking LLM and search calls,
# so FastAPI runs this in its thread pool and the event loop stays free.
@router.post("/query", response_model=QueryResponse)
def query(
    body: QueryRequest,
    background: BackgroundTasks,
    graph: Annotated[CompiledStateGraph, Depends(get_graph)],
    store: Annotated[QueryLogStore, Depends(get_query_log_store)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> QueryResponse:
    request_id = request_id_var.get() or uuid.uuid4().hex
    start = time.perf_counter()

    try:
        state = graph.invoke(
            {"question": body.question},
            config=graph_run_config(request_id, settings.environment),
        )
    except Exception as exc:
        latency_ms = _elapsed_ms(start)
        logger.exception("query failed")
        # Saved directly: background tasks do not run when the endpoint raises.
        store.save(
            QueryLogEntry(
                request_id=request_id,
                question=body.question,
                latency_ms=latency_ms,
                error=type(exc).__name__,
            )
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The answer service is temporarily unavailable. Please try again.",
        ) from exc

    response = QueryResponse(
        answer=state["answer"],
        grounded=state.get("grounded", False),
        confidence=state.get("confidence", 0.0),
        sources=state.get("sources", []),
        rewritten_query=state.get("rewritten_query", body.question),
        collections=state.get("collections", []),
        retries=state.get("retry_count", 0),
        request_id=request_id,
        latency_ms=_elapsed_ms(start),
    )
    # Written after the response is sent, so the user does not wait on the database.
    background.add_task(store.save, _log_entry(body.question, response))
    return response


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _log_entry(question: str, response: QueryResponse) -> QueryLogEntry:
    return QueryLogEntry(
        request_id=response.request_id,
        question=question,
        rewritten_query=response.rewritten_query,
        collections=response.collections,
        answer=response.answer,
        grounded=response.grounded,
        confidence=response.confidence,
        retry_count=response.retries,
        sources=[s.model_dump() for s in response.sources],
        latency_ms=response.latency_ms,
    )
