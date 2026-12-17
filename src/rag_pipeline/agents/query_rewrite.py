"""Query Rewrite agent: turns the user question into a search query and routes it
to the right collections.

Routing matters because searching every collection lets similar-sounding text from
the wrong source (say, a finance report) push out the right chunks (an HR policy).
"""

import logging
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from rag_pipeline.agents.prompts import REWRITE_RETRY, REWRITE_SYSTEM
from rag_pipeline.agents.state import RAGState

logger = logging.getLogger(__name__)


class RewriteOutput(BaseModel):
    rewritten_query: str = Field(description="The search query")
    collections: list[str] = Field(description="Collection names to search")


class StructuredLLM(Protocol):
    def invoke(self, messages: list[BaseMessage]) -> RewriteOutput: ...


class QueryRewriteAgent:
    def __init__(self, llm: StructuredLLM, collections: dict[str, str]) -> None:
        if not collections:
            raise ValueError("At least one collection is required")
        self._llm = llm
        self._collections = collections

    @classmethod
    def from_chat_model(
        cls, chat_model: BaseChatModel, collections: dict[str, str]
    ) -> "QueryRewriteAgent":
        # Structured output makes the model return JSON that matches RewriteOutput,
        # so we never parse free text.
        return cls(chat_model.with_structured_output(RewriteOutput), collections)

    def __call__(self, state: RAGState) -> dict:
        question = state["question"]
        try:
            result = self._llm.invoke(self._build_messages(state))
            query = result.rewritten_query.strip() or question
            collections = self._valid_collections(result.collections)
        except Exception:
            # Rewriting only improves search; if it fails, search with the original
            # question across all collections instead of failing the request.
            logger.exception("query rewrite failed, using original question")
            query, collections = question, list(self._collections)

        logger.info(
            "query rewritten",
            extra={"extra_fields": {"query": query, "collections": collections}},
        )
        return {"rewritten_query": query, "collections": collections}

    def _build_messages(self, state: RAGState) -> list[BaseMessage]:
        listing = "\n".join(f"- {name}: {desc}" for name, desc in self._collections.items())
        system = REWRITE_SYSTEM.format(collections=listing)
        if state.get("feedback"):
            system += REWRITE_RETRY.format(
                previous_query=state.get("rewritten_query", state["question"]),
                feedback=state["feedback"],
            )
        return [SystemMessage(content=system), HumanMessage(content=state["question"])]

    def _valid_collections(self, picked: list[str]) -> list[str]:
        """Drop names the model made up. If nothing valid is left, search everything."""
        valid = [c for c in dict.fromkeys(picked) if c in self._collections]
        if len(valid) < len(picked):
            logger.warning(
                "model picked unknown collections", extra={"extra_fields": {"picked": picked}}
            )
        return valid or list(self._collections)
