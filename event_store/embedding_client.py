"""Embedding client for cloud.ru GigaChat embedding API."""

from __future__ import annotations

import logging
import os
from typing import List, Optional

logger = logging.getLogger(__name__)


class EmbeddingClient:
    """Client for text embedding via cloud.ru OpenAI-compatible API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "ai-sage/Giga-Embeddings-instruct-3B",
    ) -> None:
        self.model = model
        self._client = self._build_client(api_key)

    def _build_client(self, api_key: Optional[str]):
        """Create OpenAI-compatible client for embeddings."""
        try:
            from openai import OpenAI
        except ImportError:  # pragma: no cover
            logger.warning("openai SDK not installed. Embeddings disabled.")
            return None

        key = api_key or os.getenv("CLOUD_API_KEY")
        if not key:
            logger.warning("No CLOUD_API_KEY set. Embeddings disabled.")
            return None

        return OpenAI(
            api_key=key,
            base_url="https://foundation-models.api.cloud.ru/v1",
        )

    def embed(self, text: str) -> Optional[List[float]]:
        """
        Get embedding vector for a text string.
        Returns None if client is not available.
        """
        if self._client is None:
            logger.warning("Embedding client not initialized, skipping: %s", text[:80])
            return None

        try:
            response = self._client.embeddings.create(
                model=self.model,
                input=text,
            )
            vector = response.data[0].embedding
            logger.info("Embedded text (dim=%d)", len(vector))
            return vector
        except Exception:
            logger.exception("Embedding failed for: %s", text[:100])
            return None

    def embed_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Embed multiple texts sequentially."""
        return [self.embed(t) for t in texts]
