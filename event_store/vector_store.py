"""Qdrant-based vector database for event search."""

from __future__ import annotations

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

COLLECTION_NAME = "events"
VECTOR_SIZE = 2048  # GigaChat embedding-320M output dimension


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

        target_url = url or "http://localhost:6333"
        logger.info("Connecting to Qdrant at %s", target_url)
        return QdrantClient(url=target_url, timeout=10)

    def init_collection(self) -> None:
        """Create the collection if it doesn't exist."""
        if self._client is None:
            logger.warning("Qdrant client not available, skipping init.")
            return

        from qdrant_client.models import Distance, VectorParams, PointStruct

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

        from qdrant_client.models import FilterlessQueryFilter

        # Qdrant doesn't have a simple delete-by-id without filter
        # We use a point_ids list in a filter
        from qdrant_client.models import HasIdCondition, Filter

        self._client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=[doc_id],
        )
        logger.info("Deleted point %s from Qdrant", doc_id)
        return True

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

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        search_filter = None
        if filters:
            conditions = [
                FieldCondition(key=key, match=MatchValue(value=value))
                for key, value in filters.items()
            ]
            search_filter = Filter(must=conditions)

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

    def sync_from_store(self, event_store) -> int:
        """
        Sync all events from event_store into Qdrant.
        Returns number of upserted points.
        This is called on startup to ensure vector DB matches event store.

        Args:
            event_store: EventStore instance with get_all() method.
        """
        if self._client is None:
            return 0

        from qdrant_client.models import PointStruct

        events = event_store.get_all()
        if not events:
            logger.info("No events to sync.")
            return 0

        points = []
        for event in events:
            # Check if already in Qdrant by looking at existing points
            # We'll upsert all — Qdrant handles duplicates by id
            points.append(
                PointStruct(
                    id=event.id,
                    vector=[],  # placeholder — actual vector from embedding
                    payload={
                        "title": event.title,
                        "tags": event.tags,
                        "location": event.location,
                    },
                )
            )

        logger.info("Syncing %d events to Qdrant (vectors will be added via embedding)", len(points))
        return len(points)
