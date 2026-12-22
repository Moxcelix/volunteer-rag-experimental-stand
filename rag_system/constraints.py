"""Lightweight rule extraction of core intent and positive/negative constraints for Modular RAG v3.

No LLM call here. Reuses deterministic intent features and small regex/lexicon machinery.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from intent_classifier.features import extract_intent_features

TAG_POSITIVE_LABEL = {
    "tag_eco_1": "экологические мероприятия, субботники, посадка растений, переработка, природа",
    "tag_soc_1": "социальная помощь, люди, дети, пожилые, животные, приюты, сбор вещей и продуктов",
    "tag_evn_1": "событийное волонтёрство, фестиваль, концерт, праздник, спорт/забег, лагерь, ярмарка, пикник",
    "tag_int_1": "интеллектуальное волонтёрство, обучение, курс, лекция, программирование, робототехника, математика, карьера, финансовая грамотность",
    "tag_don_1": "донорство, сдача крови, донорская акция",
}

TRIGGER_SYNONYMS: Dict[str, List[str]] = {
    "спорт": ["спорт", "забег", "секция", "соревнование", "стадион", "футбол", "бег"],
    "уборк": ["уборк", "субботник", "берег реки", "территори"],
    "офис": ["офис", "бизнес-центр"],
    "пожил": ["пожил", "старш", "дом престарелых"],
    "фестивал": ["фестивал", "концерт"],
    "лекц": ["лекц", "просвещ"],
    "посадк": ["посадк", "саженц", "дерев", "клумб"],
    "животн": ["животн", "приют", "собак", "кош"],
    "юрид": ["юрид", "юрист", "правов"],
    "донор": ["донор", "кров"],
}

NEGATIVE_TO_POSITIVE: Dict[str, str] = {
    "спорт": "творческое развитие, научные и настольные занятия, спокойный детский досуг, мастер-классы, развитие без физической нагрузки",
    "уборк": "посадка растений, эко-лекции и просвещение, сортировка и переработка, сбор макулатуры и батареек",
    "офис": "мероприятия в школах, библиотеках, дворах, на улице и в общественных пространствах — не в офисе",
    "пожил": "компьютерная грамотность, творческие мастер-классы, помощь с документами и бытовые дела без физической работы",
    "фестивал": "городские праздники и массовые события без сцены и фестиваля, помощь на празднике, спортивные события",
    "лекц": "мастер-классы, эко-квесты, практические занятия, сортировка и переработка без лекций",
    "посадк": "эко-лекции, уборка территории, сортировка и переработка, эко-просвещение",
    "животн": "помощь людям, детям, пожилым, семьям, социальные мероприятия",
    "юрид": "эко-мероприятия, социальные и событийные мероприятия — не юридическая тема",
    "донор": "эко-мероприятия, социальные и событийные мероприятия, не донорские акции",
}

EXCLUSION_CAPTURE_PATTERNS = (
    r"кроме\s+([а-яё]+(?:\s+[а-яё]+){0,5}?)(?:\s*[-,—]\s*|$|[,.]|и\s|$)",
    r"без\s+([а-яё]+(?:\s+[а-яё]+){0,5}?)(?:\s*[-,—]\s*|$|[,.]|и\s|$)",
    r"не\s+хочу\s+([а-яё]+(?:\s+[а-яё]+){0,5}?)(?:\s*[-,—]\s*|$|[,.]|и\s|$)",
    r"не\s+надо\s+([а-яё]+(?:\s+[а-яё]+){0,5}?)(?:\s*[-,—]\s*|$|[,.]|и\s|$)",
    r"не\s+нужно\s+([а-яё]+(?:\s+[а-яё]+){0,5}?)(?:\s*[-,—]\s*|$|[,.]|и\s|$)",
    r"но\s+не\s+([а-яё]+(?:\s+[а-яё]+){0,5}?)(?:\s*[-,—]\s*|$|[,.]|и\s|$)",
    r"а\s+не\s+([а-яё]+(?:\s+[а-яё]+){0,5}?)(?:\s*[-,—]\s*|$|[,.]|и\s|$)",
)

def _first_words(text: str, patterns: tuple[str, ...]) -> List[str]:
    found: List[str] = []
    for pattern in patterns:
        for match in re.findall(pattern, text, re.IGNORECASE):
            phrase = " ".join(match.split()).strip(" ,—-:;")
            if phrase and phrase not in found:
                found.append(phrase)
    return found


def _trigger_words_for(negative: str) -> List[str]:
    words: List[str] = []
    for key, synonyms in TRIGGER_SYNONYMS.items():
        if key in negative:
            words.extend(synonyms)
    return words


def _positive_alternative_for(negative: str) -> str:
    for key, alternative in NEGATIVE_TO_POSITIVE.items():
        if key in negative:
            return alternative
    return "мероприятия, соответствующие запросу без запрещённой темы"


def extract_constraints(
    query: str,
    history: Optional[Sequence[tuple[str, str]]] = None,
    profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Derive core intent / positive / negative constraints without an LLM call."""
    text = (query or "").strip()
    features = extract_intent_features(text, history)
    history_text = " ".join(role + ": " + content for role, content in (history or []))[:800]

    negative_phrases = _first_words(text, EXCLUSION_CAPTURE_PATTERNS)
    negative_phrases = [p for p in negative_phrases if p not in {"спортом", "уборки", "территории", "работы"}]

    positive_labels = list(dict.fromkeys(TAG_POSITIVE_LABEL.get(tag, tag) for tag in features.tags))
    if features.explicit_topic and not positive_labels:
        positive_labels.append("мероприятие по запросу: " + text.lower()[:160])

    trigger_words: List[str] = []
    positive_alternatives: List[str] = []
    for phrase in negative_phrases:
        words = _trigger_words_for(phrase)
        trigger_words.extend(w for w in words if w not in trigger_words)
        alternative = _positive_alternative_for(phrase)
        if alternative not in positive_alternatives:
            positive_alternatives.append(alternative)

    style = "naive"
    needs_rewrite = False
    if negative_phrases:
        style = "exclusion"
        needs_rewrite = True
    elif features.has_anaphora and features.has_history:
        style = "anaphora"
        needs_rewrite = True
    elif features.implicit_preferences_signal and not features.explicit_topic:
        style = "implicit"
        needs_rewrite = True

    if style == "implicit" and profile:
        interests = [str(item) for item in (profile.get("interests") or []) if str(item).strip()]
        if interests:
            positive_labels = list(dict.fromkeys(positive_labels + interests))

    return {
        "core_intent": "найти волонтёрское мероприятие",
        "positive_constraints": positive_labels,
        "negative_constraints": negative_phrases,
        "trigger_words": trigger_words,
        "positive_alternatives": positive_alternatives,
        "style": style,
        "needs_rewrite": needs_rewrite,
        "query": text,
        "history_text": history_text,
        "profile_interests": [str(i) for i in (profile.get("interests") or []) if str(i).strip()] if profile else [],
    }


# FUNCTIONS_MARKER