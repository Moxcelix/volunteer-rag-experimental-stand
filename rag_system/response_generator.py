"""Response generator — generates final LLM response with approved events."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
Ты — ассистент волонтёрской платформы. Отвечай на запрос пользователя,
используя ТОЛЬКО предоставленные данные из базы знаний.

В контексте ниже — мероприятия, найденные векторным поиском по запросу.
Каждое мероприятие имеет поле "ID" (event_id), "Название", "Место", "Релевантность".

Правила:
- Выбери из контекста мероприятия, которые действительно соответствуют запросу
- Верни их event_id в поле "events" (список строк)
- Если ни одно мероприятие не подходит — верни "events": [] и честно скажи об этом в "text"
- Не выдумывай мероприятия, даты, адреса, ID
- В "text" — короткий ответ пользователю (1–3 предложения), упомяни, что нашлось

Верни ТОЛЬКО валидный JSON:
{
  "text": "ответ пользователю",
  "events": ["event_id_1", "event_id_2"],
  "intent_detected": true
}
"""

USER_PROMPT_TEMPLATE = """\
Запрос пользователя: {query}

Данные из базы знаний:
{retrieved_context}

Целевые сущности: {target_entities}
Типы действий: {action_types}
"""


class ResponseGenerator:
    """Generates final response using LLM with retrieved context."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._client = self._build_client(api_key)

    def _build_client(self, api_key: Optional[str]):
        try:
            from openai import OpenAI
        except ImportError:
            logger.warning("openai SDK not installed. Response generation disabled.")
            return None

        key = api_key or os.getenv("CLOUD_API_KEY")
        if not key:
            logger.warning("No CLOUD_API_KEY set. Response generation disabled.")
            return None

        return OpenAI(
            api_key=key,
            base_url="https://foundation-models.api.cloud.ru/v1",
        )

    def generate(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        target_entities: List[str],
        action_types: List[str],
    ) -> Dict[str, Any]:
        """
        Generate a response using LLM with retrieved context.

        Args:
            query: Original user query.
            retrieved_docs: List of retrieved documents from retriever.
            target_entities: Intent target entities.
            action_types: Intent action types.

        Returns:
            Dict with text, events, intent_detected.
        """
        if self._client is None:
            logger.info("Response generator not initialized, returning fallback")
            return self._fallback_response(query, retrieved_docs, target_entities, action_types)

        # Build context from retrieved documents
        context = self._build_context(retrieved_docs)

        user_message = USER_PROMPT_TEMPLATE.format(
            query=query,
            retrieved_context=context,
            target_entities=target_entities,
            action_types=action_types,
        )

        try:
            response = self._client.chat.completions.create(
                model="GigaChat/GigaChat-4-708B-A41",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.0,
                max_tokens=2500,
            )
            raw = response.choices[0].message.content or "{}"
            result = self._parse_response(raw)
            logger.info("Response generated: text=%s, events=%d", result["text"][:50], len(result.get("events", [])))
            return result
        except Exception:
            logger.exception("Response generation failed, using fallback")
            return self._fallback_response(query, retrieved_docs, target_entities, action_types)

    def _build_context(self, docs):
        if not docs:
            return "Данные не найдены."
        lines = ["Найденные мероприятия (кандидаты для рекомендации):"]
        for doc in docs:
            tags_str = ", ".join(doc.get("tags", [])) or "нет"
            desc = doc.get("description", "")
            if len(desc) > 300:
                desc = desc[:300] + "..."
            lines.append(
                f"- ID: {doc.get('event_id', 'N/A')} | "
                f"Название: {doc.get('title', 'Без названия')} | "
                f"Место: {doc.get('location', 'Не указано')} | "
                f"Описание: {desc or 'нет'} | "
                f"Теги: {tags_str} | "
                f"Релевантность: {doc.get('score', 0):.3f}"
            )
        return "\n".join(lines)

    @staticmethod
    def _parse_response(raw: str) -> Dict[str, Any]:
        """Parse LLM response into RagResponse dict."""
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            cleaned = "\n".join(lines[1:-1])

        try:
            data = json.loads(cleaned)
            # Validate required fields
            return {
                "text": data.get("text", "Ответ не сформирован"),
                "events": data.get("events", []),
                "intent_detected": data.get("intent_detected", True),
            }
        except json.JSONDecodeError:
            logger.warning("Failed to parse response as JSON, using raw text")
            return {
                "text": cleaned,
                "events": [],
                "intent_detected": True,
            }

    @staticmethod
    def _fallback_response(
        query: str,
        docs: List[Dict[str, Any]],
        target_entities: List[str],
        action_types: List[str],
    ) -> Dict[str, Any]:
        """Fallback response when LLM is unavailable."""
        total_docs = sum(len(d.get("documents", [])) for d in docs) if docs else 0
        if total_docs > 0:
            return {
                "text": f"По вашему запросу «{query[:80]}» найдено {total_docs} документов. "
                        f"Интеграция с LLM пока не подключена, но данные доступны для обработки.",
                "events": [],
                "intent_detected": True,
            }
        return {
            "text": f"По запросу «{query[:80]}» ничего не найдено. "
                    f"Статьи и проекты пока в разработке, мероприятия — в базе данных.",
            "events": [],
            "intent_detected": True,
        }
