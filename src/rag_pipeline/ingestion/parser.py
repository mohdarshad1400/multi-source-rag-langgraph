"""PDF/scan parsing with Azure Document Intelligence.

We use the prebuilt-layout model with markdown output. Markdown keeps headings and
tables, which the chunker uses to split on real section boundaries instead of at
fixed character counts.
"""

import logging
from pathlib import Path

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeResult, DocumentContentFormat
from azure.core.credentials import AzureKeyCredential

from rag_pipeline.config import DocumentIntelligenceSettings
from rag_pipeline.ingestion.models import ParsedDocument

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".tiff"}


class DocumentIntelligenceParser:
    def __init__(self, settings: DocumentIntelligenceSettings) -> None:
        self._model_id = settings.model_id
        self._client = DocumentIntelligenceClient(
            endpoint=settings.endpoint,
            credential=AzureKeyCredential(settings.api_key.get_secret_value()),
        )

    def parse(self, path: Path, collection: str) -> ParsedDocument:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        logger.info("analyzing document", extra={"extra_fields": {"path": str(path)}})
        with path.open("rb") as f:
            poller = self._client.begin_analyze_document(
                self._model_id,
                body=f,
                output_content_format=DocumentContentFormat.MARKDOWN,
            )
        result: AnalyzeResult = poller.result()
        return to_parsed_document(result, path, collection)


def to_parsed_document(result: AnalyzeResult, path: Path, collection: str) -> ParsedDocument:
    """Convert the SDK result into our own model. Kept separate so it is easy to test."""
    markdown = result.content or ""
    return ParsedDocument(
        source_path=path.as_posix(),
        title=_extract_title(markdown) or path.stem.replace("_", " ").replace("-", " "),
        collection=collection,
        markdown=markdown,
        page_count=len(result.pages or []),
    )


def _extract_title(markdown: str) -> str | None:
    """Use the first top-level heading as the title, if the document has one."""
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None
