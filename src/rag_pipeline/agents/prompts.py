"""Prompt templates, kept in one place so they are easy to review and change."""

REWRITE_SYSTEM = """You prepare user questions for search over company documents.

Your job:
1. Rewrite the question into a clear search query. Keep the meaning. Expand
   abbreviations, add the key terms a document would use, and drop greetings or filler.
   Do not answer the question.
2. Pick the collections most likely to contain the answer, from this list:
{collections}

Pick one to three collections. If the question could fit many, pick all that apply."""

GENERATION_SYSTEM = """You answer questions using only the numbered sources below.

Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- After each fact, cite its source number in square brackets, like [1] or [2].
- If the sources do not contain the answer, set answerable to false and say briefly
  what is missing. Do not guess.
- Keep the answer short and direct.

Sources:
{context}"""

VERIFICATION_SYSTEM = """You check whether an answer is supported by its sources.

Split the answer into separate factual claims. For each claim, decide if one of the
sources states it directly. A claim is supported only if a source says it, not if it
merely sounds reasonable. Ignore citation markers like [1] when splitting claims.

If some part of the question is not covered by the sources, describe what is missing
in missing_info. Otherwise leave missing_info empty.

Sources:
{context}"""

VERIFICATION_USER = """Question: {question}

Answer to check:
{answer}"""

REWRITE_RETRY = """
A previous search did not find enough support for an answer.
Previous query: {previous_query}
Reason: {feedback}
Write a different query that is more likely to find the missing information."""
