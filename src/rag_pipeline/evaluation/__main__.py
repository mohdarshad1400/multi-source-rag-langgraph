"""CLI entry point. Needs Azure settings, since it runs the real graph.

Example:
    python -m rag_pipeline.evaluation --cases eval/questions.jsonl
"""

import argparse
import logging
import sys
from pathlib import Path

from rag_pipeline.config import get_settings
from rag_pipeline.core.logging import configure_logging
from rag_pipeline.evaluation.dataset import load_cases
from rag_pipeline.evaluation.runner import run_eval, write_outputs

logger = logging.getLogger("rag_pipeline.evaluation")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline on a question set")
    parser.add_argument("--cases", type=Path, required=True, help="JSON Lines file of eval cases")
    parser.add_argument("--out", type=Path, default=Path("eval/results"), help="Output folder")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)

    from rag_pipeline.agents.graph import build_default_graph

    cases = load_cases(args.cases)
    results, summary = run_eval(build_default_graph(settings), cases)
    run_dir = write_outputs(args.out, results, summary, cases_file=args.cases.as_posix())

    print((run_dir / "report.md").read_text(encoding="utf-8"))
    logger.info("eval finished", extra={"extra_fields": {"output": str(run_dir)}})
    return 1 if summary.errors else 0


if __name__ == "__main__":
    sys.exit(main())
