"""
Intent classifier powered by GigaChat API.
Handles intent classification for single and multi-turn dialogues.
"""

from __future__ import annotations

import json
import logging
from typing import Sequence

from .intent import CompositeUserIntent, IntentClassificationResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

CLASSIFICATION_SYSTEM_PROMPT = """\
Правила заполнения полей:
- is_in_scope: - is_in_scope = true ТОЛЬКО если пользователь хочет найти, изучить, получить рекомендацию или подать заявку на реальные сущности волонтёрской платформы (мероприятия, проекты, статьи, свой профиль/статистику). 
- is_in_scope = false во всех остальных случаях, ДАЖЕ если в запросе упоминаются слова волонтёр , волонтёрство или добровольчество (например: просьба написать код, текст, стих, перевести, решить задачу, поговорить на общие темы).
- target_entities: какие сущности из базы знаний нужны для ответа.
Алгоритм выбора target_entities (можно выбрать несколько):
  - ["article"] — вопросы, сфокусированные на процессе, инструкции или общем правиле. Ключевой вопрос пользователя: «Как сделать?», «Каков порядок действий?», «Какие правила?». Сюда относятся запросы на инструкцию по записи, подаче заявки, регистрации, даже если они связаны с событиями.
  - ["event"] — вопросы, сфокусированные на поиске, рекомендациях или деталях конкретного мероприятия(-ий). Ключевой вопрос пользователя: «Что/где/когда происходит?», «Порекомендуй», «Какие есть».
  - ["project"] — поиск проектов/фондов.
  - ["user_profile"] — данные профиля, часы, статус заявок.
  Может быть пустым списком [], если is_in_scope = false.
- action_types: коммуникативная цель. Допустимые значения: "recommend", "list_browse", "explain_details", "register_apply". Может быть пустым списком [].
- constraints.has_explicit_filters: есть ли явные фильтры (дата, город, возраст и т.п.).
- constraints.has_exclusions: есть ли отрицания/исключения (кроме, без, не хочу и т.п.).
- constraints.has_implicit_preferences: есть ли неявные интересы, которые нужно вывести из контекста.
- context_dependencies.requires_dialogue_history: нужно ли смотреть историю диалога (анафора, ссылка на прошлое).
- context_dependencies.requires_user_profile: нужны ли данные профиля пользователя или персональные рекомендации ("что-нибудь для меня?", данные профиля).

Верни ТОЛЬКО валидный JSON, без markdown-обёрток, без пояснений.
"""

CLASSIFICATION_USER_TEMPLATE = """\
Вопрос пользователя: {query}
{history_context}"""


# ---------------------------------------------------------------------------
# GigaChat classifier
# ---------------------------------------------------------------------------

class GigaChatIntentClassifier:
    """Intent classifier that calls GigaChat API."""

    def __init__(
        self,
        model_name: str = "GigaChat-2",
        access_token: str | None = None,
        temperature: float = 0.0,
        strict_json: bool = True,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.strict_json = strict_json
        self._client = self._build_client(access_token)

    # -- internal helpers ---------------------------------------------------

    @staticmethod
    def _build_client(access_token: str | None):
        """Lazily import and create GigaChat client."""
        try:
            from gigachat import GigaChat
        except ImportError:  # pragma: no cover
            logger.warning(
                "GigaChat SDK not installed. Running in mock mode. "
                "Install with: pip install gigachat"
            )
            return None

        if access_token:
            return GigaChat(
                credentials=access_token,
                scope="GIGACHAT_API_PERS",
                verify_ssl_certs=False,
            )
        # If no token provided, try env var
        import os
        token = os.getenv("GIGACHAT_TOKEN")
        if token:
            return GigaChat(
                credentials=token,
                scope="GIGACHAT_API_PERS",
                verify_ssl_certs=False,
            )
        # No credentials — mock mode
        logger.warning("No GigaChat credentials provided. Classification will use mock mode.")
        return None

    def _build_user_message(self, query: str, history: Sequence[tuple[str, str]] | None = None) -> str:
        """Build the user prompt, optionally including dialogue history."""
        history_context = ""
        if history:
            lines = []
            for role, content in history:
                lines.append(f"{role}: {content}")
            history_context = "История диалога:\n" + "\n".join(lines) + "\n"

        return CLASSIFICATION_USER_TEMPLATE.format(
            query=query,
            history_context=history_context,
        )

    def _parse_response(self, raw: str) -> CompositeUserIntent:
        """Parse LLM raw response into CompositeUserIntent."""
        # Strip markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            # Remove first and last lines (fences)
            cleaned = "\n".join(lines[1:-1])

        return CompositeUserIntent.from_json(cleaned)

    # -- public API ---------------------------------------------------------

    def classify(
        self,
        query: str,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> IntentClassificationResult:
        """
        Classify user intent for a single query (optionally with history).

        Args:
            query: Current user message.
            history: Optional list of (role, content) tuples for dialogue context.

        Returns:
            IntentClassificationResult with parsed intent.
        """
        user_message = self._build_user_message(query, history)
        logger.info(self.model_name)

        if self._client is None:
            # Mock mode — return a default intent without calling API
            logger.info("Mock mode: returning default intent for query: %s", query)
            result = IntentClassificationResult(
                intent=CompositeUserIntent(
                    is_in_scope=False,
                    target_entities=[],
                    action_types=[],
                ),
                raw_response="{}",
                model_name=self.model_name,
            )
            return result

        try:
            chat = self._client.chat.create(
                 {
                    "messages": [
                        {"role": "system", "content": CLASSIFICATION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    "model": self.model_name,
                    "temperature": self.temperature,
                }
            )

            raw_response = ""
            if chat and getattr(chat, "messages", None):
                parts = []
                for msg in chat.messages:
                    for part in getattr(msg, "content", None) or []:
                        if getattr(part, "text", None):
                            parts.append(part.text)
                raw_response = "".join(parts)

            logger.info("GigaChat raw response: %s", raw_response)

            intent = self._parse_response(raw_response)

            return IntentClassificationResult(
                intent=intent,
                raw_response=raw_response,
                model_name=self.model_name,
            )


        except Exception as exc:
            logger.error("Intent classification failed: %s", exc, exc_info=True)
            raise

    def classify_batch(
        self,
        queries: Sequence[str],
        histories: Sequence[Sequence[tuple[str, str]] | None] | None = None,
    ) -> list[IntentClassificationResult]:
        """
        Batch classify multiple queries sequentially.

        Args:
            queries: List of user queries.
            histories: Optional list of histories matching each query.

        Returns:
            List of IntentClassificationResult.
        """
        if histories is None:
            histories = [None] * len(queries)

        results = []
        for query, history in zip(queries, histories):
            result = self.classify(query, history)
            results.append(result)
        return results
