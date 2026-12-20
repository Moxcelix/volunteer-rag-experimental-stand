"""Query rewriter — rewrites user query based on intent analysis."""

from __future__ import annotations

import logging
import os
from typing import Optional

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
        self._client = self._build_client(api_key)

    def _build_client(self, api_key: Optional[str]):
        try:
            from openai import OpenAI
        except ImportError:
            logger.warning("openai SDK not installed. Query rewriting disabled.")
            return None

        key = api_key or os.getenv("CLOUD_API_KEY")
        if not key:
            logger.warning("No CLOUD_API_KEY set. Query rewriting disabled.")
            return None

        return OpenAI(
            api_key=key,
            base_url="https://foundation-models.api.cloud.ru/v1",
        )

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
            response = self._client.chat.completions.create(
                model="GigaChat/GigaChat-4-708B-A41",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=500,
            )
            rewritten = response.choices[0].message.content or query
            logger.info("Query rewritten: %s → %s", query, rewritten[:100])
            return rewritten.strip()
        except Exception:
            logger.exception("Query rewrite failed, using original query")
            return query
