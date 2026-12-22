"""Qdrant-based vector database for event search."""

from __future__ import annotations

import logging
import os
from typing import List

logger = logging.getLogger(__name__)

COLLECTION_NAME = "events"
VECTOR_SIZE = 2048  # Giga-Embeddings-instruct-3B output dimension
DEFAULT_QDRANT_URL = "http://localhost:6333"


class QdrantVectorStore:
    """Qdrant vector store for event semantic search."""

    def __init__(self, url: str | None = None) -> None:
        self._client = self._build_client(url)
        self._initialized = False

    def _build_client(self, url: str | None):
        try:
            from qdrant_client import QdrantClient
        except ImportError:  # pragma: no cover
            logger.warning("qdrant-client not installed. Vector search disabled.")
            return None

        target_url = url or os.getenv("QDRANT_URL", DEFAULT_QDRANT_URL)
        logger.info("Connecting to Qdrant at %s", target_url)
        return QdrantClient(url=target_url, timeout=10)

    def init_collection(self) -> None:
        """Create the collection if it doesn't exist."""
        if self._client is None:
            logger.warning("Qdrant client not available, skipping init.")
            return

        from qdrant_client.models import Distance, VectorParams

        if self._initialized:
            return

        # Check if collection exists
        collections = self._client.get_collections().collections
        collection_exists = any(c.name == COLLECTION_NAME for c in collections)

        if collection_exists:
            logger.info("Collection '%s' already exists in Qdrant.", COLLECTION_NAME)
            self._initialized = True
            return

        # Create collection with cosine distance
        self._client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )
        logger.info(
            "Created Qdrant collection '%s' (dim=%d, distance=COSINE)",
            COLLECTION_NAME,
            VECTOR_SIZE,
        )
        self._initialized = True

    def upsert(self, doc_id: str, vector: List[float], metadata: dict) -> None:
        """
        Upsert a single point into Qdrant.
        Replaces existing point with same id.
        """
        if self._client is None:
            logger.warning("Qdrant client not available, skipping upsert for %s", doc_id)
            return

        from qdrant_client.models import PointStruct

        self._client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(
                    id=doc_id,
                    vector=vector,
                    payload=metadata,
                )
            ],
        )
        logger.info("Upserted point %s into Qdrant", doc_id)

    def delete(self, doc_id: str) -> bool:
        """Delete a point by id."""
        if self._client is None:
            return False

        try:
            self._client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=[doc_id],
            )
        except Exception:
            logger.exception("Failed to delete point %s from Qdrant", doc_id)
            return False

        logger.info("Deleted point %s from Qdrant", doc_id)
        return True

    def existing_ids(self, doc_ids: List[str]) -> set[str]:
        """Return the subset of doc_ids that already exist as points in Qdrant."""
        if self._client is None or not doc_ids:
            return set()
        try:
            points = self._client.retrieve(
                collection_name=COLLECTION_NAME,
                ids=list(doc_ids),
                with_payload=False,
                with_vectors=False,
            )
        except Exception:
            logger.exception("Failed to check existing points in Qdrant")
            return set()
        return {str(point.id) for point in points}

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filters: dict | None = None,
    ) -> List[tuple[float, dict]]:
        """
        Search for top_k most similar documents.
        Returns list of (score, payload_dict) sorted descending.
        """
        if self._client is None:
            return []

        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        conditions = []
        if filters:
            for key, value in filters.items():
                if isinstance(value, (list, tuple, set)):
                    values = [item for item in value if item is not None]
                    if not values:
                        continue
                    conditions.append(
                        FieldCondition(key=key, match=MatchAny(any=list(values)))
                    )
                elif value is not None:
                    conditions.append(
                        FieldCondition(key=key, match=MatchValue(value=value))
                    )
        search_filter = Filter(must=conditions) if conditions else None

        response = self._client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            query_filter=search_filter,
            with_payload=True,
        )

        results = [
            (hit.score, hit.payload or {})
            for hit in response.points
        ]

        logger.info("Qdrant search returned %d results", len(results))
        return results

    def count(self) -> int:
        """Get total number of points in the collection."""
        if self._client is None:
            return 0

        info = self._client.get_collection(COLLECTION_NAME)
        return info.points_count
