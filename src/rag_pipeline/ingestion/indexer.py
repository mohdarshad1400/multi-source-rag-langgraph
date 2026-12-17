"""Azure AI Search index: schema creation and document upload."""

import logging

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    HnswParameters,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchAlgorithmMetric,
    VectorSearchProfile,
)

from rag_pipeline.config import AzureSearchSettings
from rag_pipeline.ingestion.models import Chunk

logger = logging.getLogger(__name__)

VECTOR_PROFILE = "hnsw-profile"
HNSW_CONFIG = "hnsw-config"
SEMANTIC_CONFIG = "default-semantic"


def build_index(name: str, embedding_dimensions: int) -> SearchIndex:
    """Index schema. Parents and children live in one index, told apart by chunk_type."""
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(name="doc_id", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="parent_id", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="chunk_type", type=SearchFieldDataType.String, filterable=True),
        SearchableField(
            name="content", type=SearchFieldDataType.String, analyzer_name="en.microsoft"
        ),
        SearchableField(name="title", type=SearchFieldDataType.String),
        SearchableField(name="section", type=SearchFieldDataType.String),
        SimpleField(
            name="collection", type=SearchFieldDataType.String, filterable=True, facetable=True
        ),
        SimpleField(name="source_path", type=SearchFieldDataType.String),
        SimpleField(name="page_number", type=SearchFieldDataType.Int32, filterable=True),
        SimpleField(
            name="ingested_at",
            type=SearchFieldDataType.DateTimeOffset,
            filterable=True,
            sortable=True,
        ),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=embedding_dimensions,
            vector_search_profile_name=VECTOR_PROFILE,
        ),
    ]

    vector_search = VectorSearch(
        algorithms=[
            HnswAlgorithmConfiguration(
                name=HNSW_CONFIG,
                parameters=HnswParameters(metric=VectorSearchAlgorithmMetric.COSINE),
            )
        ],
        profiles=[
            VectorSearchProfile(name=VECTOR_PROFILE, algorithm_configuration_name=HNSW_CONFIG)
        ],
    )

    semantic_search = SemanticSearch(
        default_configuration_name=SEMANTIC_CONFIG,
        configurations=[
            SemanticConfiguration(
                name=SEMANTIC_CONFIG,
                prioritized_fields=SemanticPrioritizedFields(
                    title_field=SemanticField(field_name="title"),
                    content_fields=[SemanticField(field_name="content")],
                    keywords_fields=[SemanticField(field_name="section")],
                ),
            )
        ],
    )

    return SearchIndex(
        name=name,
        fields=fields,
        vector_search=vector_search,
        semantic_search=semantic_search,
    )


class AzureSearchIndexer:
    def __init__(
        self, settings: AzureSearchSettings, embedding_dimensions: int, batch_size: int = 500
    ) -> None:
        credential = AzureKeyCredential(settings.api_key.get_secret_value())
        self._index_name = settings.index_name
        self._dimensions = embedding_dimensions
        self._batch_size = batch_size
        self._index_client = SearchIndexClient(endpoint=settings.endpoint, credential=credential)
        self._search_client = SearchClient(
            endpoint=settings.endpoint, index_name=settings.index_name, credential=credential
        )

    def ensure_index(self) -> None:
        index = build_index(self._index_name, self._dimensions)
        self._index_client.create_or_update_index(index)
        logger.info("index ready", extra={"extra_fields": {"index": self._index_name}})

    def delete_document(self, doc_id: str) -> int:
        """Remove old chunks of a document before re-ingesting it.

        Without this, a document that got shorter would leave stale chunks behind.
        """
        results = self._search_client.search(
            search_text="*", filter=f"doc_id eq '{doc_id}'", select=["id"]
        )
        ids = [{"id": r["id"]} for r in results]
        if ids:
            self._search_client.delete_documents(documents=ids)
        return len(ids)

    def upload(self, chunks: list[Chunk]) -> int:
        docs = [c.to_search_document() for c in chunks]
        failed = 0
        for start in range(0, len(docs), self._batch_size):
            results = self._search_client.merge_or_upload_documents(
                documents=docs[start : start + self._batch_size]
            )
            failed += sum(1 for r in results if not r.succeeded)
        if failed:
            raise RuntimeError(f"{failed} of {len(docs)} chunks failed to index")
        return len(docs)
