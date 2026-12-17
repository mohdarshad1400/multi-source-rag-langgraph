"""Runs the graph over every case, then writes per-case results and a summary report."""

import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from rag_pipeline.evaluation.dataset import EvalCase
from rag_pipeline.evaluation.metrics import CaseResult, EvalSummary, summarize

logger = logging.getLogger(__name__)


class Graph(Protocol):
    def invoke(self, inputs: dict, config: dict | None = None) -> dict: ...


def run_case(graph: Graph, case: EvalCase) -> CaseResult:
    start = time.perf_counter()
    try:
        state = graph.invoke(
            {"question": case.question},
            config={"run_name": "rag-eval", "tags": ["eval"], "metadata": {"case_id": case.id}},
        )
    except Exception as exc:
        # One failing case should not stop the run; it is counted as an error.
        logger.exception("eval case failed", extra={"extra_fields": {"case_id": case.id}})
        return CaseResult(
            case_id=case.id,
            latency_ms=int((time.perf_counter() - start) * 1000),
            error=type(exc).__name__,
        )

    return CaseResult(
        case_id=case.id,
        answer=state.get("answer", ""),
        collections=state.get("collections", []),
        source_files=[s.source_path for s in state.get("sources", [])],
        grounded=state.get("grounded", False),
        confidence=state.get("confidence", 0.0),
        retries=state.get("retry_count", 0),
        latency_ms=int((time.perf_counter() - start) * 1000),
    )


def run_eval(graph: Graph, cases: list[EvalCase]) -> tuple[list[CaseResult], EvalSummary]:
    results = []
    for i, case in enumerate(cases, start=1):
        result = run_case(graph, case)
        results.append(result)
        logger.info(
            "eval case done",
            extra={
                "extra_fields": {
                    "progress": f"{i}/{len(cases)}",
                    "case_id": case.id,
                    "grounded": result.grounded,
                    "error": result.error,
                }
            },
        )
    return results, summarize(cases, results)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: float | int | None, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value}{suffix}"


def render_report(summary: EvalSummary, cases_file: str, run_at: datetime) -> str:
    """Markdown report, ready to paste into the README after a real run."""
    rows = [
        ("Routing accuracy", _pct(summary.routing_accuracy), "expected collection was searched"),
        ("Source hit rate", _pct(summary.source_hit_rate), "an expected document was cited"),
        (
            "Grounded rate",
            _pct(summary.grounded_rate),
            "answerable questions that passed verification",
        ),
        (
            "Key facts present",
            _pct(summary.must_include_rate),
            "grounded answer contains all must_include terms",
        ),
        (
            "Correct refusal rate",
            _pct(summary.correct_refusal_rate),
            "unanswerable questions that were refused",
        ),
        ("Avg confidence", _num(summary.avg_confidence), "answerable questions"),
        ("Avg retries", _num(summary.avg_retries), "per question"),
        ("Latency p50", _num(summary.latency_p50_ms, " ms"), "end to end"),
        ("Latency p95", _num(summary.latency_p95_ms, " ms"), "end to end"),
    ]
    lines = [
        "# Evaluation report",
        "",
        f"- Run at: {run_at.strftime('%Y-%m-%d %H:%M UTC')}",
        f"- Cases file: `{cases_file}`",
        f"- Cases: {summary.total_cases} ({summary.answerable_cases} answerable, "
        f"{summary.unanswerable_cases} unanswerable), errors: {summary.errors}",
        "",
        "| Metric | Value | Meaning |",
        "|---|---|---|",
        *[f"| {name} | {value} | {meaning} |" for name, value, meaning in rows],
        "",
    ]
    return "\n".join(lines)


def write_outputs(
    out_dir: Path,
    results: list[CaseResult],
    summary: EvalSummary,
    cases_file: str,
    run_at: datetime | None = None,
) -> Path:
    run_at = run_at or datetime.now(UTC)
    run_dir = out_dir / run_at.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for result in results:
            f.write(result.model_dump_json() + "\n")
    (run_dir / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "report.md").write_text(render_report(summary, cases_file, run_at), encoding="utf-8")
    return run_dir
