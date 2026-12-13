"""Prompt templates, kept in one place so they are easy to review and change."""

REWRITE_SYSTEM = """You prepare user questions for search over company documents.

Your job:
1. Rewrite the question into a clear search query. Keep the meaning. Expand
   abbreviations, add the key terms a document would use, and drop greetings or filler.
   Do not answer the question.
2. Pick the collections most likely to contain the answer, from this list:
{collections}

Pick one to three collections. If the question could fit many, pick all that apply."""

REWRITE_RETRY = """
A previous search did not find enough support for an answer.
Previous query: {previous_query}
Reason: {feedback}
Write a different query that is more likely to find the missing information."""
