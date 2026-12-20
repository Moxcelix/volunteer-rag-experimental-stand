"""Retriever — fetches documents from vector stores and mock stores."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Result from a single vector store search."""
    store_name: str
    documents: List[Dict[str, Any]]
    query: str


class MockStore:
    """Mock store that always returns 'nothing found'."""

    def search(self, query: str) -> List[Dict[str, Any]]:
        logger.info("Mock store search (no results): %s", query[:80])
        return []


class QdrantRetriever:
    """Retriever for Qdrant vector store (events)."""

    def __init__(self, qdrant_url: Optional[str] = None) -> None:
        self._client = self._build_client(qdrant_url)

    def _build_client(self, qdrant_url: Optional[str]):
        try:
            from qdrant_client import QdrantClient
        except ImportError:
            logger.warning("qdrant-client not installed.")
            return None

        url = qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")
        return QdrantClient(url=url, timeout=10)

    def search(
        self,
        query_vector: List[float],
        query_text: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Search events in Qdrant by vector similarity."""
        if self._client is None:
            logger.warning("Qdrant client not available")
            return []

        try:
            response = self._client.query_points(
                collection_name="events",
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )

            results = []
            for hit in response.points:
                payload = hit.payload or {}
                results.append({
                    "event_id": payload.get("event_id", hit.id),
                    "title": payload.get("title", ""),
                    "description": payload.get("description", ""),
                    "location": payload.get("location", ""),
                    "tags": payload.get("tags", []),
                    "score": round(hit.score, 4),
                })

            logger.info("Qdrant search returned %d results", len(results))
            return results
        except Exception:
            logger.exception("Qdrant search failed")
            return []


class EventStoreRetriever:
    """Retriever for in-memory event store (uses store singleton)."""

    def __init__(self, store=None) -> None:
        self._store = store

    def search_by_id(self, event_id: str) -> Optional[dict]:
        """Get a single event by ID."""
        if self._store is None:
            return None
        event = self._store.get(event_id)
        if event:
            return event.to_dict()
        return None


class Retriever:
    """Main retriever that coordinates searches across all stores."""

    def __init__(
        self,
        qdrant_url: Optional[str] = None,
        event_store=None,
    ) -> None:
        self.qdrant = QdrantRetriever(qdrant_url)
        self.articles = MockStore()
        self.projects = MockStore()
        self.events_by_id = EventStoreRetriever(event_store)

    def search(
        self,
        query_vector: List[float],
        query_text: str,
        targets: List[str],
        top_k: int = 5,
    ) -> List[SearchResult]:
        """
        Search across multiple stores based on targets.

        Args:
            query_vector: Embedding vector for the query.
            query_text: Original query text.
            targets: List of stores to search (e.g., ["events", "articles"]).
            top_k: Number of results per store.

        Returns:
            List of SearchResult objects.
        """
        results = []

        if "events" in targets:
            docs = self.qdrant.search(query_vector, query_text, top_k)
            results.append(SearchResult(
                store_name="events",
                documents=docs,
                query=query_text,
            ))

        if "articles" in targets:
            docs = self.articles.search(query_text)
            results.append(SearchResult(
                store_name="articles",
                documents=docs,
                query=query_text,
            ))

        if "projects" in targets:
            docs = self.projects.search(query_text)
            results.append(SearchResult(
                store_name="projects",
                documents=docs,
                query=query_text,
            ))

        total = sum(len(r.documents) for r in results)
        logger.info("Retriever: %d stores searched, %d total documents", len(results), total)
        return results
