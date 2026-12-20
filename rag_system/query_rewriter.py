"""Query rewriter — rewrites user query based on intent analysis."""

from __future__ import annotations

import logging
from typing import Optional

from shared.llm_client import (
    DEFAULT_CHAT_MODEL,
    build_cloud_client,
    chat_completion,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
Ты — система переписывания запросов для волонтёрской RAG-системы.
Твоя задача — улучшить запрос пользователя на основе контекста.

Правила:
- Если reason = "implicit_preferences" → добавь неявные предпочтения из контекста
- Если reason = "recommend_with_exclusions" → добавь явные исключения в запрос
- Если reason = "dialogue_history_required" → разреши анафору, замени "эти", "первое" на конкретные значения
- Верни ТОЛЬКО переписанный запрос, без кавычек, без пояснений
- Если переписывание не нужно — верни исходный запрос
"""


class QueryRewriter:
    """Rewrites queries using LLM based on intent analysis."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._client = build_cloud_client(api_key, component="Query rewriting")

    def rewrite(
        self,
        query: str,
        reason: str,
        context: Optional[str] = None,
    ) -> str:
        """
        Rewrite a query based on the reason and optional context.

        Args:
            query: Original user query.
            reason: Why rewrite is needed (from IntentAnalysis).
            context: Additional context (dialogue history, profile info).

        Returns:
            Rewritten query string.
        """
        if self._client is None:
            logger.info("Query rewriter not initialized, returning original query")
            return query

        user_msg = f"reason: {reason}\noriginal_query: {query}"
        if context:
            user_msg += f"\ncontext: {context}"

        try:
            rewritten = chat_completion(
                self._client,
                model=DEFAULT_CHAT_MODEL,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_msg,
                temperature=0.0,
                max_tokens=500,
            )
            rewritten = rewritten.strip() or query
            logger.info("Query rewritten: %s → %s", query, rewritten[:100])
            return rewritten
        except Exception:
            logger.exception("Query rewrite failed, using original query")
            return query
