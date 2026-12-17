"""Generation agent: writes an answer from the retrieved documents, with citations."""

import logging
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from rag_pipeline.agents.context import format_context
from rag_pipeline.agents.prompts import GENERATION_SYSTEM
from rag_pipeline.agents.state import RAGState

logger = logging.getLogger(__name__)

NO_DOCUMENTS_ANSWER = "No relevant documents were found for this question."


class GenerationOutput(BaseModel):
    answer: str = Field(description="The answer, with [n] citations after each fact")
    answerable: bool = Field(description="False if the sources do not contain the answer")
    cited_sources: list[int] = Field(description="Source numbers used in the answer")


class StructuredLLM(Protocol):
    def invoke(self, messages: list[BaseMessage]) -> GenerationOutput: ...


class GenerationAgent:
    def __init__(self, llm: StructuredLLM) -> None:
        self._llm = llm

    @classmethod
    def from_chat_model(cls, chat_model: BaseChatModel) -> "GenerationAgent":
        return cls(chat_model.with_structured_output(GenerationOutput))

    def __call__(self, state: RAGState) -> dict:
        documents = state.get("documents", [])
        if not documents:
            # Nothing to answer from, so skip the LLM call entirely.
            return {"answer": NO_DOCUMENTS_ANSWER, "answerable": False, "cited_sources": []}

        # Unlike query rewrite, there is no useful fallback here: if the model call
        # fails we cannot answer, so the error goes up to the API layer.
        result = self._llm.invoke(
            [
                SystemMessage(content=GENERATION_SYSTEM.format(context=format_context(documents))),
                HumanMessage(content=state["question"]),
            ]
        )
        cited = sorted({n for n in result.cited_sources if 1 <= n <= len(documents)})
        logger.info(
            "answer generated",
            extra={"extra_fields": {"answerable": result.answerable, "cited": cited}},
        )
        return {"answer": result.answer, "answerable": result.answerable, "cited_sources": cited}
