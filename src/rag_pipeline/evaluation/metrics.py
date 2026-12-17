"""Scoring. Every metric is a plain function over results, so it is easy to test and explain.

Metrics are split by case type:
- answerable cases: did we route right, find the right document, give a grounded answer
  that contains the key facts?
- unanswerable cases: did we refuse instead of making something up?
"""

import math
from pathlib import PurePath

from pydantic import BaseModel, Field

from rag_pipeline.evaluation.dataset import EvalCase


class CaseResult(BaseModel):
    case_id: str
    answer: str = ""
    collections: list[str] = Field(default_factory=list)
    source_files: list[str] = Field(default_factory=list)
    grounded: bool = False
    confidence: float = 0.0
    retries: int = 0
    latency_ms: int = 0
    error: str | None = None


class EvalSummary(BaseModel):
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    errors: int
    routing_accuracy: float | None
    source_hit_rate: float | None
    grounded_rate: float | None
    must_include_rate: float | None
    correct_refusal_rate: float | None
    avg_confidence: float | None
    avg_retries: float | None
    latency_p50_ms: int | None
    latency_p95_ms: int | None


def file_name(path: str) -> str:
    """Compare sources by file name, so 'data/hr/handbook.pdf' matches 'handbook.pdf'."""
    return PurePath(path.replace("\\", "/")).name


def percentile(values: list[int], pct: float) -> int | None:
    """Nearest-rank percentile: the smallest value with at least pct% of values at or below it."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 3) if total else None


def summarize(cases: list[EvalCase], results: list[CaseResult]) -> EvalSummary:
    by_id = {r.case_id: r for r in results}
    paired = [(c, by_id[c.id]) for c in cases if c.id in by_id]
    ok = [(c, r) for c, r in paired if r.error is None]

    answerable = [(c, r) for c, r in ok if c.answerable]
    unanswerable = [(c, r) for c, r in ok if not c.answerable]

    routed = [(c, r) for c, r in answerable if c.expected_collection]
    with_sources = [(c, r) for c, r in answerable if c.expected_sources]
    with_keywords = [(c, r) for c, r in answerable if c.must_include]

    routing_hits = sum(1 for c, r in routed if c.expected_collection in r.collections)
    source_hits = sum(
        1
        for c, r in with_sources
        if {file_name(s) for s in c.expected_sources} & {file_name(s) for s in r.source_files}
    )
    grounded_hits = sum(1 for _, r in answerable if r.grounded)
    keyword_hits = sum(
        1
        for c, r in with_keywords
        if r.grounded and all(k.lower() in r.answer.lower() for k in c.must_include)
    )
    refusal_hits = sum(1 for _, r in unanswerable if not r.grounded)

    latencies = [r.latency_ms for _, r in ok]
    return EvalSummary(
        total_cases=len(cases),
        answerable_cases=sum(1 for c in cases if c.answerable),
        unanswerable_cases=sum(1 for c in cases if not c.answerable),
        errors=sum(1 for _, r in paired if r.error is not None),
        routing_accuracy=_rate(routing_hits, len(routed)),
        source_hit_rate=_rate(source_hits, len(with_sources)),
        grounded_rate=_rate(grounded_hits, len(answerable)),
        must_include_rate=_rate(keyword_hits, len(with_keywords)),
        correct_refusal_rate=_rate(refusal_hits, len(unanswerable)),
        avg_confidence=(
            round(sum(r.confidence for _, r in answerable) / len(answerable), 3)
            if answerable
            else None
        ),
        avg_retries=round(sum(r.retries for _, r in ok) / len(ok), 2) if ok else None,
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
    )
