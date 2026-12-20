"""Query rewriter — rewrites user query based on intent analysis."""

from __future__ import annotations

import logging
from typing import Optional

from shared.llm_client import (
    DEFAULT_CHAT_MODEL,
    TokenUsage,
    build_cloud_client,
    chat_completion,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
Ты — система переписывания запросов для волонтёрской RAG-системы.
Твоя задача — улучшить запрос пользователя на основе контекста, профиля и интересов.

Правила:
- Если reason = "implicit_preferences" → добавь неявные предпочтения из профиля пользователя (интересы и «о себе»)
- Если reason = "recommend_with_exclusions" → обязательно добавь явные исключения в запрос и используй интересы и «о себе» из профиля, чтобы сформулировать, что именно искать.
  Если исключаемая тема упоминается в профиле или в «о себе» — удали её оттуда и не учитывай в переписанном запросе.
  Пример: запрос «порекомендуй что-нибудь кроме юридической темы», интересы профиля «экологические и социальные» → «порекомендуй экологические и социальные мероприятия, кроме юридической темы».
- Если reason = "dialogue_history_required" → разреши анафору, замени "эти", "первое" на конкретные значения из истории диалога (учитывая профиль)
- Верни ТОЛЬКО переписанный запрос, без кавычек, без пояснений
- Если переписывание не нужно — верни исходный запрос
"""


class QueryRewriter:
    """Rewrites queries using LLM based on intent analysis and user profile."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._client = build_cloud_client(api_key, component="Query rewriting")

    @staticmethod
    def _format_profile(profile: Optional[dict]) -> str:
        """Format user profile (interests + about) for the rewrite prompt."""
        if not profile:
            return ""
        lines = []
        interests = profile.get("interests") or []
        if interests:
            lines.append(f"- интересы: {', '.join(str(item) for item in interests)}")
        about = str(profile.get("about") or "").strip()
        if about:
            lines.append(f"- о себе: {about}")
        return "\n".join(lines)

    def rewrite(
        self,
        query: str,
        reason: str,
        context: Optional[str] = None,
        profile: Optional[dict] = None,
        usage: Optional[TokenUsage] = None,
    ) -> str:
        """
        Rewrite a query based on the reason, context and user profile.

        Args:
            query: Original user query.
            reason: Why rewrite is needed (from IntentAnalysis).
            context: Additional context (dialogue history).
            profile: Optional user profile dict {"interests": [...], "about": "..."}.
            usage: Optional token usage accumulator.

        Returns:
            Rewritten query string.
        """
        if self._client is None:
            logger.info("Query rewriter not initialized, returning original query")
            return query

        user_msg = f"reason: {reason}\noriginal_query: {query}"
        if context:
            user_msg += f"\ncontext: {context}"
        profile_text = self._format_profile(profile)
        if profile_text:
            user_msg += f"\nuser_profile:\n{profile_text}"

        try:
            rewritten = chat_completion(
                self._client,
                model=DEFAULT_CHAT_MODEL,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_msg,
                temperature=0.0,
                max_tokens=500,
                usage=usage,
            )
            rewritten = rewritten.strip() or query
            logger.info("Query rewritten: %s → %s", query, rewritten[:100])
            return rewritten
        except Exception:
            logger.exception("Query rewrite failed, using original query")
            return query
