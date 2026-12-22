"""Embedding client for cloud.ru GigaChat embedding API."""

from __future__ import annotations

import logging
from typing import List, Optional

from shared.llm_client import (
    DEFAULT_EMBEDDING_MODEL,
    TokenUsage,
    build_cloud_client,
)

logger = logging.getLogger(__name__)


class EmbeddingClient:
    """Client for text embedding via cloud.ru OpenAI-compatible API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.model = model
        self._client = build_cloud_client(api_key, component="Embeddings")

    @property
    def is_available(self) -> bool:
        """True when the embedding API client is configured."""
        return self._client is not None

    def embed(self, text: str, usage: Optional[TokenUsage] = None) -> Optional[List[float]]:
        """
        Get embedding vector for a text string.
        Returns None if client is not available.
        """
        if self._client is None:
            logger.warning("Embedding client not initialized, skipping: %s", text[:80])
            return None

        if usage is not None:
            usage.embedding_calls += 1
        try:
            response = self._client.embeddings.create(
                model=self.model,
                input=text,
            )
            if usage is not None:
                usage.add_embedding_response(response)
            vector = response.data[0].embedding
            logger.info("Embedded text (dim=%d)", len(vector))
            return vector
        except Exception:
            logger.exception("Embedding failed for: %s", text[:100])
            return None

    def embed_batch(
        self,
        texts: List[str],
        usage: Optional[TokenUsage] = None,
    ) -> List[Optional[List[float]]]:
        """Embed multiple texts sequentially."""
        return [self.embed(t, usage=usage) for t in texts]
