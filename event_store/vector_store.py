"""In-memory vector database with similarity search."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class VectorDocument:
    """A document stored in the vector database."""
    doc_id: str
    vector: List[float]
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "vector": self.vector,
            "metadata": self.metadata,
        }


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """Simple in-memory vector store with cosine similarity search."""

    def __init__(self, dimension: int = 0) -> None:
        self._dimension = dimension
        self._documents: dict[str, VectorDocument] = {}

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def count(self) -> int:
        return len(self._documents)

    def add(self, doc: VectorDocument) -> None:
        """Add a document to the store."""
        if self._dimension == 0:
            self._dimension = len(doc.vector)
        elif self._dimension != len(doc.vector):
            raise ValueError(
                f"Dimension mismatch: expected {self._dimension}, "
                f"got {len(doc.vector)}"
            )
        self._documents[doc.doc_id] = doc
        logger.info("Added vector doc: %s (dim=%d)", doc.doc_id, len(doc.vector))

    def remove(self, doc_id: str) -> bool:
        """Remove a document by id."""
        if doc_id in self._documents:
            del self._documents[doc_id]
            return True
        return False

    def search(self, query_vector: List[float], top_k: int = 5) -> List[tuple[float, VectorDocument]]:
        """
        Search for the top_k most similar documents.
        Returns list of (similarity_score, VectorDocument) sorted descending.
        """
        if not self._documents:
            return []

        scores = []
        for doc_id, doc in self._documents.items():
            sim = _cosine_similarity(query_vector, doc.vector)
            scores.append((sim, doc))

        scores.sort(key=lambda x: x[0], reverse=True)
        return scores[:top_k]

    def get(self, doc_id: str) -> Optional[VectorDocument]:
        """Get a document by id."""
        return self._documents.get(doc_id)

    def clear(self) -> None:
        """Remove all documents."""
        self._documents.clear()
        self._dimension = 0
