"""
Intent classifier powered by GigaChat via cloud.ru (OpenAI-compatible API).
Handles intent classification for single and multi-turn dialogues.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from shared.llm_client import (
    DEFAULT_CHAT_MODEL,
    TokenUsage,
    build_cloud_client,
    chat_completion,
)
from shared.text_utils import format_dialogue_history, strip_code_fences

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
- context_dependencies.requires_user_profile: true для личных данных профиля или запросов на рекомендацию ("порекомендуй", "подбери", "что мне подойдёт").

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
        model_name: str = DEFAULT_CHAT_MODEL,
        access_token: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self._client = build_cloud_client(
            access_token,
            component="Intent classification",
        )

    # -- internal helpers ---------------------------------------------------

    def _build_user_message(self, query: str, history: Sequence[tuple[str, str]] | None = None) -> str:
        """Build the user prompt, optionally including dialogue history."""
        history_context = ""
        if history:
            history_context = "История диалога:\n" + format_dialogue_history(history) + "\n"

        return CLASSIFICATION_USER_TEMPLATE.format(
            query=query,
            history_context=history_context,
        )

    def _parse_response(self, raw: str) -> CompositeUserIntent:
        """Parse LLM raw response into CompositeUserIntent."""
        return CompositeUserIntent.from_json(strip_code_fences(raw))

    # -- public API ---------------------------------------------------------

    def classify(
        self,
        query: str,
        history: Sequence[tuple[str, str]] | None = None,
        usage: Optional[TokenUsage] = None,
    ) -> IntentClassificationResult:
        """
        Classify user intent for a single query (optionally with history).

        Args:
            query: Current user message.
            history: Optional list of (role, content) tuples for dialogue context.
            usage: Optional token usage accumulator.

        Returns:
            IntentClassificationResult with parsed intent.
        """
        user_message = self._build_user_message(query, history)

        if self._client is None:
            # Mock mode — return a default intent without calling API
            logger.info("Mock mode: returning default intent for query: %s", query)
            return IntentClassificationResult(
                intent=CompositeUserIntent(
                    is_in_scope=False,
                    target_entities=[],
                    action_types=[],
                ),
                raw_response="{}",
                model_name=self.model_name,
            )

        try:
            raw_response = chat_completion(
                self._client,
                model=self.model_name,
                system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
                user_prompt=user_message,
                temperature=self.temperature,
                max_tokens=2500,
                usage=usage,
            )
        except Exception:
            logger.exception("Intent classification failed")
            raise

        logger.info("GigaChat raw response: %s", raw_response)
        return IntentClassificationResult(
            intent=self._parse_response(raw_response),
            raw_response=raw_response,
            model_name=self.model_name,
        )

    def classify_batch(
        self,
        queries: Sequence[str],
        histories: Sequence[Sequence[tuple[str, str]] | None] | None = None,
        usage: Optional[TokenUsage] = None,
    ) -> list[IntentClassificationResult]:
        """
        Batch classify multiple queries sequentially.

        Args:
            queries: List of user queries.
            histories: Optional list of histories matching each query.
            usage: Optional token usage accumulator.

        Returns:
            List of IntentClassificationResult.
        """
        if histories is None:
            histories = [None] * len(queries)

        results = []
        for query, history in zip(queries, histories):
            result = self.classify(query, history, usage=usage)
            results.append(result)
        return results
