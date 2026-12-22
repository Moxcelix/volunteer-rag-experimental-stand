"""Query rewriter — rewrites user query based on intent analysis (v2) or an external prompt (v3)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from shared.llm_client import (
    DEFAULT_CHAT_MODEL,
    TokenUsage,
    build_cloud_client,
    chat_completion,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """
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
    """Rewrites queries using LLM based on intent analysis (v2) or an external system prompt (v3)."""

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
        profile: Optional[Dict[str, Any]] = None,
        usage: Optional[TokenUsage] = None,
        max_tokens: int = 200,
    ) -> str:
        """Rewrite a query based on reason, context and user profile (v2 path)."""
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
                max_tokens=max_tokens,
                usage=usage,
            )
        except Exception as exc:  # noqa: BLE001 - pipeline must survive rewriter failure
            logger.warning("Query rewrite failed (%s), using original query", exc)
            return query

        if not rewritten:
            logger.warning("Empty rewrite answer, keeping original query")
            return query.strip()

        return rewritten.strip().strip("\"'“”` \n")

    def rewrite_with_prompt(
        self,
        system_prompt: str,
        query: str,
        max_tokens: int = 100,
        context: Optional[str] = None,
        usage: Optional[TokenUsage] = None,
    ) -> str:
        """Rewrite using an externally built system prompt (used by v3 prompt assembler)."""
        if self._client is None:
            logger.info("Query rewriter not initialized, returning original query")
            return query.strip()

        tracker = usage or TokenUsage()
        messages = [{"role": "system", "content": system_prompt}]
        if context:
            messages.append({"role": "user", "content": context})
        messages.append({"role": "user", "content": "Перепиши запрос: " + str(query)})

        try:
            answer = chat_completion(
                messages=messages,
                temperature=0.0,
                max_tokens=max_tokens,
                model=DEFAULT_CHAT_MODEL,
                usage=tracker,
            )
        except Exception as exc:  # noqa: BLE001 - pipeline must survive rewriter failure
            logger.warning("Query rewrite (custom prompt) failed (%s), using original query", exc)
            return query.strip()

        if not answer:
            logger.warning("Empty rewrite answer, keeping original query")
            return query.strip()
        answer = answer.strip().strip("\"'“”` \n")
        if answer.startswith("```"):
            answer = answer.strip("`").strip()
        first_line = answer.splitlines()[0].strip() if answer else ""
        if first_line and len(first_line) >= 3:
            return first_line
        return answer if answer else query.strip()