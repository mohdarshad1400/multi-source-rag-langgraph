"""Embeddings with Azure OpenAI."""

import logging

from langsmith import traceable
from openai import AzureOpenAI

from rag_pipeline.config import AzureOpenAISettings

logger = logging.getLogger(__name__)


class AzureOpenAIEmbedder:
    def __init__(self, settings: AzureOpenAISettings, batch_size: int = 64) -> None:
        self._deployment = settings.embedding_deployment
        self._dimensions = settings.embedding_dimensions
        self._batch_size = batch_size
        # The OpenAI client retries 429s and 5xx errors with backoff on its own.
        self._client = AzureOpenAI(
            azure_endpoint=settings.endpoint,
            api_key=settings.api_key.get_secret_value(),
            api_version=settings.api_version,
            max_retries=5,
        )

    @traceable(run_type="embedding", name="azure_openai_embed")
    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = self._client.embeddings.create(
                model=self._deployment,
                input=batch,
                dimensions=self._dimensions,
            )
            # The API returns items with an index; sort to be safe about order.
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        logger.info("embedded chunks", extra={"extra_fields": {"count": len(texts)}})
        return vectors
