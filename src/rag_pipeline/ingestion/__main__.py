"""CLI entry point.

Example:
    python -m rag_pipeline.ingestion \
        --input data/hr_policies --collection hr_policies --create-index
"""

import argparse
import logging
import sys
from pathlib import Path

from rag_pipeline.config import get_settings
from rag_pipeline.core.logging import configure_logging
from rag_pipeline.ingestion.chunker import ParentChildChunker
from rag_pipeline.ingestion.embedder import AzureOpenAIEmbedder
from rag_pipeline.ingestion.indexer import AzureSearchIndexer
from rag_pipeline.ingestion.parser import DocumentIntelligenceParser
from rag_pipeline.ingestion.pipeline import IngestionPipeline

logger = logging.getLogger("rag_pipeline.ingestion")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest documents into Azure AI Search")
    parser.add_argument("--input", type=Path, required=True, help="File or folder to ingest")
    parser.add_argument(
        "--collection",
        required=True,
        help="Collection name used for routing, e.g. hr_policies or finance_reports",
    )
    parser.add_argument("--create-index", action="store_true", help="Create or update the index")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)

    indexer = AzureSearchIndexer(settings.azure_search, settings.azure_openai.embedding_dimensions)
    if args.create_index:
        indexer.ensure_index()

    pipeline = IngestionPipeline(
        parser=DocumentIntelligenceParser(settings.doc_intelligence),
        chunker=ParentChildChunker(),
        embedder=AzureOpenAIEmbedder(settings.azure_openai),
        indexer=indexer,
    )

    if args.input.is_file():
        pipeline.ingest_file(args.input, args.collection)
        return 0

    report = pipeline.ingest_directory(args.input, args.collection)
    logger.info(
        "ingestion finished",
        extra={
            "extra_fields": {
                "files": report.files_processed,
                "chunks": report.chunks_indexed,
                "failed": report.failed_files,
            }
        },
    )
    return 1 if report.failed_files else 0


if __name__ == "__main__":
    sys.exit(main())
