"""Modular RAG v3: heuristic prompt assembly + one strict LLM rewrite call."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from event_store.vector_store import QdrantVectorStore
from intent_classifier.classifier import GigaChatIntentClassifier
from rag_system.base import BaseRagPipeline
from rag_system.constraints import extract_constraints
from rag_system.prompt_assembler import assemble_rewrite_prompt
from rag_system.query_rewriter import QueryRewriter
from rag_system.response_generator import ResponseGenerator
from rag_system.retriever import Retriever, SearchResult
from shared.llm_client import TokenUsage

logger = logging.getLogger(__name__)

V3_REWRITE_MAX_TOKENS = 100


class RagPipelineV3(BaseRagPipeline):
    """Modular RAG v3: prompt assembler + one bounded rewriter + original query fallback."""

    rag_type = "modular_v3"

    def __init__(
        self,
        api_key: Optional[str] = None,
        qdrant_url: Optional[str] = None,
        event_store=None,
        embedding_client=None,
        intent_classifier: Optional[GigaChatIntentClassifier] = None,
        vector_store: Optional[QdrantVectorStore] = None,
    ) -> None:
        self.classifier = intent_classifier or GigaChatIntentClassifier(access_token=api_key)
        self.embedding_client = embedding_client
        self.rewriter = QueryRewriter(api_key=api_key) if api_key else None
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
        logger.info("=== RAG v3 Pipeline start: %%s ===", query[:80])

        constraints = extract_constraints(query, history, profile)
        style = constraints.get("style", "naive")
        needs_rewrite = bool(constraints.get("needs_rewrite"))

        rewritten_query = query
        retrieval_queries: List[str] = [query]
        strategy = "query_rewrite" if needs_rewrite else "naive"

        rewriter_ready = self.rewriter is not None and getattr(self.rewriter, "_client", None) is not None
        if needs_rewrite and rewriter_ready:
            prompt = assemble_rewrite_prompt(constraints)
            try:
                rewritten_query = self.rewriter.rewrite_with_prompt(
                    system_prompt=prompt,
                    query=query,
                    max_tokens=V3_REWRITE_MAX_TOKENS,
                    usage=tracker,
                )
                if rewritten_query and rewritten_query.strip():
                    retrieval_queries = [rewritten_query]
                    logger.info("RAG v3 rewrite (%%s): %%s → %%s", style, query[:60], rewritten_query[:100])
                else:
                    strategy = "naive"
                    logger.warning("RAG v3 rewriter returned empty, fallback to original query")
            except Exception as exc:  # noqa: BLE001 - keep the pipeline alive
                logger.warning("RAG v3 rewriter failed (%%s), fallback to original query", exc)

        elif needs_rewrite:
            strategy = "naive"
            logger.info("RAG v3 rewriter unavailable, strategy=naive on original query")

        if not needs_rewrite:
            logger.info("RAG v3 strategy=naive (no rewrite needed)")

        vector = self.embedding_client.embed(query if not needs_rewrite else rewritten_query, usage=tracker) if self.embedding_client else None
        search_results = self._retrieve(retrieval_queries, top_k, tracker) if vector else []
        if not search_results and needs_rewrite:
            logger.info("RAG v3 retrieval empty on clean query, fallback to original query")
            vector = self.embedding_client.embed(query, usage=tracker) if self.embedding_client else None
            search_results = self._retrieve([query], top_k, tracker) if vector else []

        all_docs = []
        for sr in search_results:
            for doc in sr.documents:
                doc["store"] = sr.store_name
                all_docs.append(doc)

        generation_query = rewritten_query if needs_rewrite else query
        response = self.generator.generate(
            query=generation_query,
            retrieved_docs=all_docs,
            target_entities=["event"],
            action_types=["recommend"],
            usage=tracker,
        )

        logger.info("=== RAG v3 Pipeline complete ===")
        return {
            "rag_type": self.rag_type,
            "retrieval_strategy": strategy,
            "constraints": constraints,
            "rewritten_query": rewritten_query,
            "retrieval_queries": retrieval_queries,
            "search_results": [
                {"store": sr.store_name, "count": len(sr.documents), "documents": sr.documents}
                for sr in search_results
            ],
            "response": response,
            "token_usage": tracker.to_dict(),
        }

    def _retrieve(
        self,
        queries: List[str],
        top_k: int,
        tracker: TokenUsage,
    ) -> List[SearchResult]:
        merged: Dict[str, Dict[str, Dict[str, Any]]] = {}

        for text in dict.fromkeys(item for item in queries if item):
            vector = self.embedding_client.embed(text, usage=tracker) if self.embedding_client else None
            if not vector:
                continue

            results = self.retriever.search(
                query_vector=vector,
                query_text=text,
                targets=["events"],
                top_k=top_k,
            )
            if not results or not any(sr.documents for sr in results):
                continue

            for sr in results:
                bucket = merged.setdefault(sr.store_name, {})
                for doc in sr.documents:
                    event_id = doc.get("event_id", "")
                    current = bucket.get(event_id)
                    if current is None or doc.get("score", 0) > current.get("score", 0):
                        bucket[event_id] = doc

        combined: List[SearchResult] = []
        for store_name, docs_map in merged.items():
            docs = sorted(docs_map.values(), key=lambda doc: doc.get("score", 0), reverse=True)[:top_k]
            combined.append(SearchResult(store_name=store_name, documents=docs, query=queries[0] if queries else ""))
        return combined



