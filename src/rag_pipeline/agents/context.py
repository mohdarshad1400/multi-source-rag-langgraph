"""Formats retrieved documents as numbered sources for the LLM prompts.

Generation and verification use the same format, so a citation [2] means the same
document in both steps.
"""

from rag_pipeline.retrieval.models import RetrievedDocument


def format_context(documents: list[RetrievedDocument]) -> str:
    blocks = []
    for i, doc in enumerate(documents, start=1):
        header = f"[{i}] {doc.title}"
        if doc.section:
            header += f" | {doc.section}"
        header += f" (page {doc.page_number})"
        blocks.append(f"{header}\n{doc.content}")
    return "\n\n".join(blocks)
