"""Verification agent: checks the answer against the sources and scores confidence.

The LLM only judges each claim as supported or not. The confidence score is then
computed in code as (supported claims / total claims). A number the model makes up
would be hard to explain; a ratio of checked claims is easy to explain and to debug.
"""

import logging
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from rag_pipeline.agents.context import format_context
from rag_pipeline.agents.prompts import VERIFICATION_SYSTEM, VERIFICATION_USER
from rag_pipeline.agents.state import RAGState

logger = logging.getLogger(__name__)


class ClaimCheck(BaseModel):
    claim: str
    supported: bool
    source: int | None = Field(default=None, description="Source number that supports it")


class VerificationOutput(BaseModel):
    claims: list[ClaimCheck]
    missing_info: str = Field(default="", description="What the sources do not cover")


class StructuredLLM(Protocol):
    def invoke(self, messages: list[BaseMessage]) -> VerificationOutput: ...


class VerificationAgent:
    def __init__(self, llm: StructuredLLM, min_confidence: float = 0.7) -> None:
        self._llm = llm
        self._min_confidence = min_confidence

    @classmethod
    def from_chat_model(
        cls, chat_model: BaseChatModel, min_confidence: float = 0.7
    ) -> "VerificationAgent":
        return cls(chat_model.with_structured_output(VerificationOutput), min_confidence)

    def __call__(self, state: RAGState) -> dict:
        if not state.get("answerable", False):
            note = state.get("answer", "")
            return self._not_grounded(
                feedback=f"The sources did not answer the question. Generator said: {note}"
            )

        try:
            result = self._llm.invoke(self._build_messages(state))
        except Exception:
            # Fail closed: if we cannot check the answer, we do not return it as verified.
            logger.exception("verification failed")
            return {**self._not_grounded(feedback=""), "verification_error": True}

        claims = result.claims
        if not claims:
            return self._not_grounded(feedback="The answer had no checkable claims.")

        unsupported = [c.claim for c in claims if not c.supported]
        confidence = round((len(claims) - len(unsupported)) / len(claims), 2)
        grounded = confidence >= self._min_confidence

        logger.info(
            "answer verified",
            extra={
                "extra_fields": {
                    "claims": len(claims),
                    "unsupported": len(unsupported),
                    "confidence": confidence,
                    "grounded": grounded,
                }
            },
        )
        return {
            "confidence": confidence,
            "grounded": grounded,
            "unsupported_claims": unsupported,
            "verification_error": False,
            "feedback": "" if grounded else self._feedback(unsupported, result.missing_info),
        }

    def _build_messages(self, state: RAGState) -> list[BaseMessage]:
        return [
            SystemMessage(
                content=VERIFICATION_SYSTEM.format(context=format_context(state["documents"]))
            ),
            HumanMessage(
                content=VERIFICATION_USER.format(question=state["question"], answer=state["answer"])
            ),
        ]

    @staticmethod
    def _feedback(unsupported: list[str], missing_info: str) -> str:
        parts = []
        if unsupported:
            parts.append("Claims not supported by the sources: " + "; ".join(unsupported))
        if missing_info:
            parts.append(f"Missing from the sources: {missing_info}")
        return " ".join(parts)

    @staticmethod
    def _not_grounded(feedback: str) -> dict:
        return {
            "confidence": 0.0,
            "grounded": False,
            "unsupported_claims": [],
            "verification_error": False,
            "feedback": feedback,
        }
