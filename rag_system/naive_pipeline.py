"""Naive RAG pipeline — query → embedding → vector search → LLM."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from event_store.vector_store import QdrantVectorStore
from rag_system.base import BaseRagPipeline
from rag_system.response_generator import ResponseGenerator
from rag_system.retriever import Retriever, SearchResult
from shared.llm_client import TokenUsage

logger = logging.getLogger(__name__)


class NaiveRagPipeline(BaseRagPipeline):
    """Simplest RAG: no intent classification, no query rewriting."""

    rag_type = "naive"

    def __init__(
        self,
        api_key: Optional[str] = None,
        qdrant_url: Optional[str] = None,
        embedding_client=None,
        vector_store: Optional[QdrantVectorStore] = None,
        retriever: Optional[Retriever] = None,
        generator: Optional[ResponseGenerator] = None,
    ) -> None:
        self.embedding_client = embedding_client
        self.retriever = retriever or Retriever(
            qdrant_url=qdrant_url,
            vector_store=vector_store,
        )
        self.generator = generator or ResponseGenerator(api_key=api_key)

    def run(
        self,
        query: str,
        history: Optional[List[tuple[str, str]]] = None,
        top_k: int = 5,
        usage: Optional[TokenUsage] = None,
        profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Naive flow: embed query text, search events, ask LLM (profile is ignored)."""
        tracker = usage or TokenUsage()
        logger.info("=== Naive RAG Pipeline start: %s ===", query[:80])

        search_results: List[SearchResult] = []
        if self.embedding_client is not None:
            query_vector = self.embedding_client.embed(query, usage=tracker)
            if query_vector:
                search_results = self.retriever.search(
                    query_vector=query_vector,
                    query_text=query,
                    targets=["events"],
                    top_k=top_k,
                )
            else:
                logger.warning("Naive RAG: embedding failed, skipping retrieval")
        else:
            logger.info("Naive RAG: embedding client unavailable")

        all_docs = []
        for sr in search_results:
            for doc in sr.documents:
                doc["store"] = sr.store_name
                all_docs.append(doc)

        response = self.generator.generate(
            query=query,
            retrieved_docs=all_docs,
            target_entities=[],
            action_types=[],
            usage=tracker,
        )

        logger.info("=== Naive RAG Pipeline complete ===")
        return {
            "rag_type": self.rag_type,
            "rewritten_query": query,
            "search_results": [
                {
                    "store": sr.store_name,
                    "count": len(sr.documents),
                    "documents": sr.documents,
                }
                for sr in search_results
            ],
            "response": response,
            "token_usage": tracker.to_dict(),
        }
