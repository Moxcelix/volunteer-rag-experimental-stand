"""
Modular RAG v2 pipeline.

Flow:
  IntentClassifier (rules-first + LLM fallback) → IntentAnalyzer
      → strategy routing:
          query_rewrite — exclusions / anaphora / implicit preferences
          hyde          — vague/undirected query (HyDE hypothetical document + original query)
          naive         — direct query with explicit topic/tags
      → Retriever (metadata filters, fallback without filter / to events)
      → ResponseGenerator (LLM → JSON response)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from event_store.vector_store import QdrantVectorStore
from intent_classifier.classifier import GigaChatIntentClassifier
from intent_classifier.intent import CompositeUserIntent
from rag_system.base import BaseRagPipeline
from rag_system.hyde import HyDEGenerator
from rag_system.intent_analyzer import IntentAnalysis, analyze_intent
from rag_system.query_rewriter import QueryRewriter
from rag_system.response_generator import ResponseGenerator
from rag_system.retriever import Retriever, SearchResult
from shared.llm_client import TokenUsage
from shared.text_utils import format_dialogue_history

logger = logging.getLogger(__name__)


class RagPipelineV2(BaseRagPipeline):
    """Modular RAG v2 with intent-driven strategy routing (naive/HyDE/rewrite)."""

    rag_type = "modular_v2"

    def __init__(
        self,
        api_key: Optional[str] = None,
        qdrant_url: Optional[str] = None,
        event_store=None,
        embedding_client=None,
        intent_classifier: Optional[GigaChatIntentClassifier] = None,
        vector_store: Optional[QdrantVectorStore] = None,
    ) -> None:
        self.classifier = intent_classifier or GigaChatIntentClassifier(
            access_token=api_key,
        )
        self.embedding_client = embedding_client
        self.rewriter = QueryRewriter(api_key=api_key)
        self.hyde_generator = HyDEGenerator(api_key=api_key)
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
        tracker = usage or TokenUsage()
        logger.info("=== RAG v2 Pipeline start: %s ===", query[:80])

        classification = self.classifier.classify(query, history, usage=tracker)
        intent: CompositeUserIntent = classification.intent
        analysis: IntentAnalysis = analyze_intent(intent)

        strategy = analysis.retrieval_strategy or "naive"
        if analysis.needs_query_rewrite:
            strategy = "query_rewrite"
        elif strategy == "query_rewrite":
            strategy = "naive"

        rewritten_query = query
        hyde_query: Optional[str] = None
        retrieval_queries: List[str] = [query]

        if strategy == "query_rewrite" and analysis.needs_query_rewrite:
            context = format_dialogue_history(history) if history else None
            rewritten_query = self.rewriter.rewrite(
                query,
                analysis.rewrite_reason,
                context,
                profile=profile,
                usage=tracker,
            )
            retrieval_queries = [rewritten_query]
            logger.info(
                "RAG v2 strategy=query_rewrite (%s): %s → %s",
                analysis.rewrite_reason,
                query[:60],
                rewritten_query[:60],
            )
        elif strategy == "hyde":
            hyde_query = self.hyde_generator.generate(query, history=history, profile=profile, usage=tracker)
            if hyde_query:
                retrieval_queries = [hyde_query] # <-- ИСПРАВЛЕНИЕ: ищем только по HyDE
                logger.info("RAG v2 strategy=hyde: %s", hyde_query[:100])
            else:
                strategy = "naive"
                retrieval_queries = [query]
        else:
            logger.info("RAG v2 strategy=naive")

        search_results = self._retrieve(
            retrieval_queries,
            intent,
            analysis,
            top_k,
            tracker,
        )

        all_docs = []
        for sr in search_results:
            for doc in sr.documents:
                doc["store"] = sr.store_name
                all_docs.append(doc)

        generation_query = rewritten_query if strategy == "query_rewrite" else query
        response = self.generator.generate(
            query=generation_query,
            retrieved_docs=all_docs,
            target_entities=intent.target_entities,
            action_types=intent.action_types,
            usage=tracker,
        )

        logger.info("=== RAG v2 Pipeline complete (strategy=%s) ===", strategy)
        return {
            "rag_type": self.rag_type,
            "retrieval_strategy": strategy,
            "intent": intent.to_dict(),
            "analysis": {
                "needs_query_rewrite": analysis.needs_query_rewrite,
                "rewrite_reason": analysis.rewrite_reason,
                "search_targets": analysis.search_targets,
                "filters": {"tags": list(analysis.filters.tags)},
                "retrieval_strategy": strategy,
                "is_oos": analysis.is_oos,
            },
            "rewritten_query": rewritten_query,
            "hyde_query": hyde_query,
            "retrieval_queries": retrieval_queries,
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

    def _retrieve(
        self,
        queries: List[str],
        intent: CompositeUserIntent,
        analysis: IntentAnalysis,
        top_k: int,
        tracker: TokenUsage,
    ) -> List[SearchResult]:
        targets = list(analysis.search_targets) or (["events"] if intent.is_in_scope else [])
        if not targets or self.embedding_client is None:
            logger.info("No search targets or embedding unavailable")
            return []

        filters = {"tags": list(analysis.filters.tags)} if analysis.filters.tags else None
        merged: Dict[str, Dict[str, Dict[str, Any]]] = {}

        for text in dict.fromkeys(item for item in queries if item):
            vector = self.embedding_client.embed(text, usage=tracker)
            if not vector:
                logger.warning("Embedding failed, skipping retrieval for: %s", text[:80])
                continue

            results = self._search_with_vector(vector, text, targets, top_k, filters)
            if filters and not any(sr.documents for sr in results):
                logger.info("Filtered retrieval empty for '%s', retrying without filter", text[:60])
                results = self._search_with_vector(vector, text, targets, top_k, None)
            if not any(sr.documents for sr in results) and "events" not in targets:
                logger.info("Retrieval empty for %s, retrying events", targets)
                results = self._search_with_vector(vector, text, ["events"], top_k, filters)
                if filters and not any(sr.documents for sr in results):
                    results = self._search_with_vector(vector, text, ["events"], top_k, None)

            for sr in results:
                bucket = merged.setdefault(sr.store_name, {})
                for doc in sr.documents:
                    event_id = doc.get("event_id", "")
                    current = bucket.get(event_id)
                    if current is None or doc.get("score", 0) > current.get("score", 0):
                        bucket[event_id] = doc

        combined: List[SearchResult] = []
        for store_name, docs_map in merged.items():
            docs = sorted(
                docs_map.values(),
                key=lambda doc: doc.get("score", 0),
                reverse=True,
            )[:top_k]
            combined.append(SearchResult(
                store_name=store_name,
                documents=docs,
                query=queries[0] if queries else "",
            ))
        return combined

    def _search_with_vector(
        self,
        query_vector: List[float],
        query_text: str,
        targets: List[str],
        top_k: int,
        filters: Optional[Dict[str, Any]],
    ) -> List[SearchResult]:
        return self.retriever.search(
            query_vector=query_vector,
            query_text=query_text,
            targets=targets,
            top_k=top_k,
            filters=filters,
        )
