"""Prompt Assembler for Modular RAG v3 — turns constraints into one strict rewriter prompt.

The function never calls an LLM. It only builds a system prompt that forces the rewriter to:
- return ONLY the final search query (max_tokens is enforced by caller);
- fully remove negative trigger words;
- use positive alternatives instead;
- never explain.
"""

from __future__ import annotations

from typing import Any, Dict

SYSTEM_PREFIX = (
    "Ты — эксперт по оптимизации поисковых запросов для векторной базы волонтёрских мероприятий. "
    "Ты НЕ отвечаешь пользователю и НЕ классифицируешь. Ты возвращаешь ТОЛЬКО итоговый поисковый запрос."
)


def _join(items: list[Any]) -> str:
    return "; ".join(str(item).strip() for item in items if str(item).strip())


def _format_history(history_text: str) -> str:
    if not history_text:
        return ""
    return "История диалога (для разрешения анафоры):\n" + history_text + "\n"


def _format_profile(interests: list[Any]) -> str:
    if not interests:
        return ""
    return "Интересы профиля, которые можно использовать как позитивное направление:\n" + _join(interests) + "\n"


def _template_exclusion(constraints: Dict[str, Any]) -> str:
    positive = _join(constraints.get("positive_constraints") or ["мероприятие по запросу"])
    negative = _join(constraints.get("negative_constraints") or [])
    triggers = _join(constraints.get("trigger_words") or [])
    alternatives = _join(constraints.get("positive_alternatives") or ["мероприятие, соответствующее запросу без запрещённой темы"])
    return f"""{SYSTEM_PREFIX}

Пользователь ищет: {positive}

ВАЖНОЕ ОГРАНИЧЕНИЕ (негативное ограничение): пользователь категорически исключает {negative}.

Задача:
1. Сформулируй поисковый запрос для векторной базы, который найдёт нужное, но ПОЛНОСТЬЮ УБИРАЕТ слова-триггеры: {triggers}.
2. НЕ вставляй в итоговый запрос слова-триггеры, их формы и синонимы.
3. Используй только позитивные альтернативы: {alternatives}.
4. Не объясняй, не классифицируй, не добавляй «кроме/без/не». Верни ТОЛЬКО один короткий поисковый запрос на русском.
"""


def _template_anaphora(constraints: Dict[str, Any]) -> str:
    positive = _join(constraints.get("positive_constraints") or ["мероприятие по запросу"])
    history = _format_history(constraints.get("history_text") or "")
    return f"""{SYSTEM_PREFIX}

{history}Пользователь ищет: {positive}

Разреши анафору («эти», «первое», «а в…») по истории диалога, подставь явную тему, перепиши исходный запрос в один конкретный поисковый запрос для векторной базы.
Не объясняй и не классифицируй. Верни ТОЛЬКО один короткий поисковый запрос на русском.
"""


def _template_implicit(constraints: Dict[str, Any]) -> str:
    positive = _join(constraints.get("positive_constraints") or ["интересное волонтёрское мероприятие"])
    profile = _format_profile(constraints.get("profile_interests") or [])
    forbidden = "что-нибудь; интересное; посоветуй; порекомендуй; что выбрать"
    return f"""{SYSTEM_PREFIX}

{profile}Пользователь не назвал конкретную тему — запрос размытый: {positive}

Задача:
1. Преврати размытый запрос в конкретный поисковый запрос, используя интересы профиля если они есть.
2. Убери шумовые слова-триггеры: {forbidden}.
3. Верни конкретный поисковый запрос, по которому можно искать мероприятия в векторной базе.
Не объясняй и не классифицируй. Верни ТОЛЬКО один короткий поисковый запрос на русском.
"""


def assemble_rewrite_prompt(constraints: Dict[str, Any]) -> str:
    """Build a strict single rewriter prompt from deterministic constraints.

    Templates:
    - exclusion: negative constraint + trigger words + positive alternatives;
    - anaphora: history-based resolution of «эти/первое/а в…»;
    - implicit: vague query + profile interests, remove vague trigger words.
    """
    style = constraints.get("style", "naive")
    if style == "anaphora":
        return _template_anaphora(constraints)
    if style == "implicit":
        return _template_implicit(constraints)
    return _template_exclusion(constraints)
