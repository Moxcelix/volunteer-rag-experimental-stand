"""HyDE — hypothetical document embeddings query expansion."""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from shared.llm_client import (
    DEFAULT_CHAT_MODEL,
    TokenUsage,
    build_cloud_client,
    chat_completion,
)
from shared.text_utils import format_dialogue_history

logger = logging.getLogger(__name__)

HYDE_SYSTEM_PROMPT = """\
Ты помогаешь искать волонтёрские мероприятия. По запросу пользователя напиши 1–3 предложения,
описывающие идеальное подходящее мероприятие: тематика, для кого оно, какие задачи и атмосфера.
Не придумывай конкретные названия, даты, адреса и ID. Верни только текст описания.
"""

HYDE_USER_TEMPLATE = "Запрос пользователя: {query}\n{history_context}{profile_context}"


class HyDEGenerator:
    """Generates a hypothetical document text for a vague user query."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._client = build_cloud_client(api_key, component="HyDE")

    @staticmethod
    def _format_profile(profile: Optional[dict]) -> str:
        if not profile:
            return ""
        parts = []
        interests = profile.get("interests") or []
        if interests:
            parts.append(f"- интересы: {', '.join(str(item) for item in interests)}")
        about = str(profile.get("about") or "").strip()
        if about:
            parts.append(f"- о себе: {about}")
        return "\n".join(parts)

    def generate(
        self,
        query: str,
        history: Optional[Sequence[tuple[str, str]]] = None,
        profile: Optional[dict] = None,
        usage: Optional[TokenUsage] = None,
    ) -> Optional[str]:
        if self._client is None:
            logger.info("HyDE client not initialized, skipping HyDE generation")
            return None

        history_context = ""
        if history:
            history_context = "История диалога:\n" + format_dialogue_history(history) + "\n"
        profile_text = self._format_profile(profile)
        profile_context = f"Профиль пользователя:\n{profile_text}\n" if profile_text else ""

        user_message = HYDE_USER_TEMPLATE.format(
            query=query,
            history_context=history_context,
            profile_context=profile_context,
        )
        try:
            raw = chat_completion(
                self._client,
                model=DEFAULT_CHAT_MODEL,
                system_prompt=HYDE_SYSTEM_PROMPT,
                user_prompt=user_message,
                temperature=0.0,
                max_tokens=300,
                usage=usage,
            )
            text = raw.strip()
            if not text:
                return None
            logger.info("HyDE generated description (%d chars)", len(text))
            return text
        except Exception:
            logger.exception("HyDE generation failed")
            return None
