"""LangSmith tracing helpers.

LangChain and LangGraph send traces to LangSmith on their own when the standard
LANGSMITH_TRACING, LANGSMITH_API_KEY and LANGSMITH_PROJECT variables are set. Every
graph node and LLM call shows up as a step in the trace. Our own non-LangChain calls
(Azure AI Search, embeddings) are added with @traceable in their modules.

Note: langsmith caches these variables when it first reads them, so they must be set
before the app starts, not changed at runtime.
"""

import logging
import os

from langsmith.utils import tracing_is_enabled

logger = logging.getLogger(__name__)


def log_tracing_status() -> bool:
    """Log at startup whether traces will be sent, and warn on a half-done setup."""
    enabled = bool(tracing_is_enabled())
    if enabled and not os.getenv("LANGSMITH_API_KEY"):
        logger.warning("LANGSMITH_TRACING is on but LANGSMITH_API_KEY is empty; traces will fail")
    logger.info(
        "langsmith tracing",
        extra={
            "extra_fields": {
                "enabled": enabled,
                "project": os.getenv("LANGSMITH_PROJECT", "default"),
            }
        },
    )
    return enabled


def graph_run_config(request_id: str, environment: str) -> dict:
    """Run config for one graph call.

    The request_id goes into the trace metadata, so a request seen in our API logs
    can be found in LangSmith by searching for the same id.
    """
    return {
        "run_name": "rag-query",
        "tags": [environment],
        "metadata": {"request_id": request_id},
    }
