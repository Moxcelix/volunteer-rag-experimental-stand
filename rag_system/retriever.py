"""Retriever — fetches documents from vector stores and mock stores."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from event_store.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Result from a single vector store search."""
    store_name: str
    documents: List[Dict[str, Any]]
    query: str


class MockStore:
    """Store that always returns 'nothing found' (articles/projects placeholders)."""

    def __init__(self, name: str = "mock") -> None:
        self._name = name

    def search(
        self,
        query_vector: List[float],
        query_text: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        logger.info("Mock store '%s' search (no results): %s", self._name, query_text[:80])
        return []


class QdrantRetriever:
    """Retriever for Qdrant vector store (events)."""

    def __init__(
        self,
        qdrant_url: Optional[str] = None,
        vector_store: Optional[QdrantVectorStore] = None,
    ) -> None:
        self._vector_store = vector_store or QdrantVectorStore(url=qdrant_url)

    def search(
        self,
        query_vector: List[float],
        query_text: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search events in Qdrant by vector similarity with optional metadata filters."""
        results = []
        for score, payload in self._vector_store.search(query_vector, top_k=top_k, filters=filters):
            results.append({
                "event_id": payload.get("event_id", ""),
                "title": payload.get("title", ""),
                "description": payload.get("description", ""),
                "location": payload.get("location", ""),
                "tags": payload.get("tags", []),
                "score": round(score, 4),
            })
        logger.info("Qdrant search returned %d results", len(results))
        return results


class EventStoreRetriever:
    """Retriever for in-memory event store (direct id lookups)."""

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
        vector_store: Optional[QdrantVectorStore] = None,
    ) -> None:
        self.qdrant = QdrantRetriever(qdrant_url=qdrant_url, vector_store=vector_store)
        self.articles = MockStore("articles")
        self.projects = MockStore("projects")
        self.events_by_id = EventStoreRetriever(event_store)
        self._stores = {
            "events": self.qdrant,
            "articles": self.articles,
            "projects": self.projects,
        }

    def search(
        self,
        query_vector: List[float],
        query_text: str,
        targets: List[str],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Search across the requested stores.

        Args:
            query_vector: Embedding vector for the query.
            query_text: Original query text.
            targets: Stores to search (e.g., ["events", "articles"]).
            top_k: Number of results per store.
            filters: Optional metadata filters passed to vector stores.

        Returns:
            List of SearchResult objects.
        """
        results = []
        for target in targets:
            store = self._stores.get(target)
            if store is None:
                logger.warning("Unknown search target: %s", target)
                continue
            results.append(SearchResult(
                store_name=target,
                documents=store.search(query_vector, query_text, top_k, filters=filters),
                query=query_text,
            ))

        total = sum(len(r.documents) for r in results)
        logger.info("Retriever: %d stores searched, %d total documents", len(results), total)
        return results
