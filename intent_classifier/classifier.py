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

from .features import extract_intent_features
from .intent import CompositeUserIntent, IntentClassificationResult
from .resolver import resolve_intent

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

CLASSIFICATION_SYSTEM_PROMPT = """\
Ты — классификатор запросов волонтёрской платформы. Сейчас база знаний — ВОЛОНТЁРСКИЕ МЕРОПРИЯТИЯ.
Это fallback для неоднозначных запросов. Верни ТОЛЬКО валидный JSON, без markdown-обёрток и пояснений:
{
  "is_in_scope": true,
  "target_entities": ["event"],
  "action_types": ["recommend"],
  "needs_query_rewrite": false,
  "rewrite_reason": "",
  "retrieval_strategy": "naive",
  "filters": {"tags": []}
}

Правила:
- is_in_scope: true для запросов про волонтёрские мероприятия/проекты/статьи/профиль;
  false для «напиши код/стих/текст», перевода, решения задач, общих разговоров.
- target_entities: ["event"] по умолчанию; ["article"] только для явных вопросов «как оформить/правила/порядок»;
  ["project"] для проектов/фондов; ["user_profile"] для профиля; [] для OOS.
- action_types: "recommend", "list_browse", "explain_details", "register_apply".
- needs_query_rewrite: true если запрос нужно переписать перед поиском:
  * исключения/отрицания («кроме», «без», «не хочу», «не подходит») → rewrite_reason="recommend_with_exclusions";
  * неявные предпочтения из профиля/контекста → "implicit_preferences";
  * анафора/нужна история → "dialogue_history_required";
  иначе false и "".
- rewrite_reason: "", "implicit_preferences", "recommend_with_exclusions", "dialogue_history_required".
- retrieval_strategy: "query_rewrite" если needs_query_rewrite=true; иначе "hyde" для размытых/общих запросов
  без явного направления (например, «посоветуй что-нибудь интересное»); "naive" для прямых запросов с явной темой/направлением.
- filters: {"tags": [...]} — только явные направления из запроса:
  tag_eco_1: эко/экология/природа/уборка/посадка/переработка/мусор/батарейки/макулатура;
  tag_soc_1: социальное/помощь людям, детям, пожилым, семьям, животным/приюты;
  tag_evn_1: событийное/фестиваль/концерт/праздник/спорт/забег/лагерь/ярмарка/пикник;
  tag_int_1: интеллектуальное/обучение/курс/лекция/программирование/робототехника/математика/карьера/финансы;
  tag_don_1: донорство/сдать кровь/донор.
  Если явного направления нет — [].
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
        use_llm_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.use_llm_fallback = use_llm_fallback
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
        Classify user intent: deterministic rules first, LLM fallback only when
        rules have no confident signal.

        Args:
            query: Current user message.
            history: Optional list of (role, content) tuples for dialogue context.
            usage: Optional token usage accumulator.

        Returns:
            IntentClassificationResult with parsed intent.
        """
        features = extract_intent_features(query, history)
        rules_intent = resolve_intent(features)

        if (
            self._client is None
            or not self.use_llm_fallback
            or not features.needs_llm_fallback
        ):
            logger.info(
                "Rules-first intent: in_scope=%s rewrite=%s (%s) tags=%s fallback=%s",
                rules_intent.is_in_scope,
                rules_intent.needs_query_rewrite,
                rules_intent.rewrite_reason,
                rules_intent.filters.tags,
                features.needs_llm_fallback,
            )
            return IntentClassificationResult(
                intent=rules_intent,
                raw_response="",
                model_name=self.model_name,
            )

        # Ambiguous query: ask LLM with a small flat schema, fall back to rules
        # on any API / JSON failure instead of failing the whole request.
        try:
            user_message = self._build_user_message(query, history)
            raw_response = chat_completion(
                self._client,
                model=self.model_name,
                system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
                user_prompt=user_message,
                temperature=self.temperature,
                max_tokens=800,
                usage=usage,
            )
            logger.info("GigaChat fallback raw response: %s", raw_response)
            intent = self._parse_response(raw_response)
            return IntentClassificationResult(
                intent=intent,
                raw_response=raw_response,
                model_name=self.model_name,
            )
        except Exception:
            logger.exception(
                "LLM fallback classification failed, using rule-based intent"
            )
            return IntentClassificationResult(
                intent=rules_intent,
                raw_response="",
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
