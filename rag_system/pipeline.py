"""
RAG Pipeline — main orchestrator.

Flow:
  Query → IntentClassifier → IntentAnalyzer → QueryRewriter
      → Retriever (Qdrant + mock stores)
      → ResponseGenerator (LLM → JSON response)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from event_store.vector_store import QdrantVectorStore
from intent_classifier.classifier import GigaChatIntentClassifier, IntentClassificationResult
from intent_classifier.intent import CompositeUserIntent
from rag_system.base import BaseRagPipeline
from rag_system.intent_analyzer import IntentAnalysis, analyze_intent
from rag_system.query_rewriter import QueryRewriter
from rag_system.retriever import Retriever, SearchResult
from rag_system.response_generator import ResponseGenerator
from shared.llm_client import TokenUsage
from shared.text_utils import format_dialogue_history

logger = logging.getLogger(__name__)


class RagPipeline(BaseRagPipeline):
    """End-to-end modular RAG pipeline for volunteer platform queries."""

    rag_type = "modular"

    def __init__(
        self,
        api_key: Optional[str] = None,
        qdrant_url: Optional[str] = None,
        event_store=None,
        embedding_client=None,
        intent_classifier: Optional[GigaChatIntentClassifier] = None,
        vector_store: Optional[QdrantVectorStore] = None,
    ) -> None:
        # Use provided classifier or create new one
        self.classifier = intent_classifier or GigaChatIntentClassifier(
            access_token=api_key,
        )

        # Embedding client for vector search
        self.embedding_client = embedding_client

        # Pipeline components
        self.rewriter = QueryRewriter(api_key=api_key)
        self.retriever = Retriever(
            qdrant_url=qdrant_url,
            event_store=event_store,
            vector_store=vector_store,
        )
        self.generator = ResponseGenerator(api_key=api_key)

    def run(
        self,
        query: str,
        history: Optional[List[tuple[str, str]]] = None,
        top_k: int = 5,
        usage: Optional[TokenUsage] = None,
        profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Run the full RAG pipeline for a single query.

        Args:
            query: User query.
            history: Optional dialogue history.
            top_k: Number of results per store.
            usage: Optional token usage accumulator.
            profile: Optional user profile dict (interests + about) for rewriting.

        Returns:
            Dict with keys: rag_type, intent, analysis, rewritten_query,
            search_results, response, token_usage
        """
        tracker = usage or TokenUsage()
        logger.info("=== RAG Pipeline start: %s ===", query[:80])

        # Step 1: Classify intent
        classification: IntentClassificationResult = self.classifier.classify(
            query,
            history,
            usage=tracker,
        )
        intent: CompositeUserIntent = classification.intent
        logger.info("Intent classified: %s", intent.to_dict())

        # Step 2: Analyze intent
        analysis: IntentAnalysis = analyze_intent(intent)
        logger.info("Analysis: targets=%s, rewrite=%s", analysis.search_targets, analysis.needs_query_rewrite)

        # Step 3: Rewrite query if needed
        rewritten_query = query
        if analysis.needs_query_rewrite:
            context = format_dialogue_history(history) if history else None
            rewritten_query = self.rewriter.rewrite(
                query,
                analysis.rewrite_reason,
                context,
                profile=profile,
                usage=tracker,
            )
            logger.info("Query rewritten: %s → %s", query[:60], rewritten_query[:60])

        # Step 4: Retrieve from stores
        search_results: List[SearchResult] = []
        targets = list(analysis.search_targets)
        filters = {"tags": list(analysis.filters.tags)} if analysis.filters.tags else None
        if targets and self.embedding_client:
            query_vector = self.embedding_client.embed(rewritten_query, usage=tracker)
            if query_vector:
                search_results = self._search_with_vector(
                    query_vector,
                    rewritten_query,
                    targets,
                    top_k,
                    filters,
                )
                if filters and not any(sr.documents for sr in search_results):
                    logger.info("Filtered retrieval returned no documents, retrying without tag filter")
                    search_results = self._search_with_vector(
                        query_vector,
                        rewritten_query,
                        targets,
                        top_k,
                        None,
                    )
                if not any(sr.documents for sr in search_results) and "events" not in targets:
                    logger.info("Retrieval returned no documents for %s, retrying events", targets)
                    search_results = self._search_with_vector(
                        query_vector,
                        rewritten_query,
                        ["events"],
                        top_k,
                        filters,
                    )
                    if filters and not any(sr.documents for sr in search_results):
                        search_results = self._search_with_vector(
                            query_vector,
                            rewritten_query,
                            ["events"],
                            top_k,
                            None,
                        )
            else:
                logger.warning("Embedding failed, skipping retrieval")
        else:
            logger.info("No search targets or embedding unavailable")

        # Step 5: Generate response
        all_docs = []
        for sr in search_results:
            for doc in sr.documents:
                doc["store"] = sr.store_name
                all_docs.append(doc)

        response = self.generator.generate(
            query=rewritten_query,
            retrieved_docs=all_docs,
            target_entities=intent.target_entities,
            action_types=intent.action_types,
            usage=tracker,
        )

        logger.info("=== RAG Pipeline complete ===")
        return {
            "rag_type": self.rag_type,
            "intent": intent.to_dict(),
            "analysis": {
                "needs_query_rewrite": analysis.needs_query_rewrite,
                "rewrite_reason": analysis.rewrite_reason,
                "search_targets": analysis.search_targets,
                "filters": {"tags": list(analysis.filters.tags)},
                "retrieval_strategy": analysis.retrieval_strategy,
                "is_oos": analysis.is_oos,
            },
            "rewritten_query": rewritten_query,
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

    def _search_with_vector(
        self,
        query_vector: List[float],
        query_text: str,
        targets: List[str],
        top_k: int,
        filters: Optional[Dict[str, Any]],
    ) -> List[SearchResult]:
        """Run retriever for the given targets and optional metadata filters."""
        return self.retriever.search(
            query_vector=query_vector,
            query_text=query_text,
            targets=targets,
            top_k=top_k,
            filters=filters,
        )
