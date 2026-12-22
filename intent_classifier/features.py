"""Rule-based extraction of elementary intent features from user queries."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List, Optional, Sequence

# Order defines deterministic tag ordering in filters.
TAG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "tag_eco_1",
        re.compile(
            r"(?iu)(эколог\w*|эко(?:\b|[- ])|природ\w*|субботник\w*|уборк\w*|"
            r"посад\w*|саженц\w*|дерев\w*|цвет\w*|клумб\w*|сквер\w*|двор\w*|"
            r"благоустр\w*|озеленен\w*|переработк\w*|мусор\w*|макулатур\w*|"
            r"батаре[йе]к\w*|пластик\w*|раздельн\w*\s+сбор\w*)"
        ),
    ),
    (
        "tag_soc_1",
        re.compile(
            r"(?iu)(социальн\w*|приют\w*|бездомн\w*|животн\w*|нуждающ\w*|"
            r"престарел\w*|детск\w*\s+дом\w*|"
            r"(?:помощь|помочь|помог\w*|помога\w*)\s+"
            r"(?:люд\w*|дет\w*|детей|семь\w*|пожил\w*|животн\w*)|"
            r"сбор\w*\s+(?:вещ\w*|продукт\w*|корм\w*)|продуктов\w*\s+банк\w*|"
            r"продовольствен\w*\s+банк\w*|вещи\s+для)"
        ),
    ),
    (
        "tag_evn_1",
        re.compile(
            r"(?iu)(событийн\w*|фестивал\w*|концерт\w*|праздник\w*|спорт\w*|"
            r"забег\w*|лагер\w*|ярмарк\w*|пикник\w*|массов\w*\s+событ\w*)"
        ),
    ),
    (
        "tag_int_1",
        re.compile(
            r"(?iu)(интеллектуальн\w*|обучен\w*|образова\w*|курс\w*|лекц\w*|"
            r"программир\w*|программист\w*|scratch|python|робот\w*|"
            r"робототехник\w*|математ\w*|карьер\w*|професс\w*|"
            r"профориентац\w*|финансов\w*|финанс\w*|грамотност\w*|экскурси\w*|"
            r"книжн\w*)"
        ),
    ),
    (
        "tag_don_1",
        re.compile(r"(?iu)(донор\w*|кровь|крови|кров\w*|сда\w*\s+кров\w*)"),
    ),
]

EXCLUSIONS_RE = re.compile(
    r"(?iu)\b(?:кроме|без|не\s+хочу|не\s+надо|не\s+нужно|не\s+подходит|"
    r"не\s+интересует|исключ\w*|за\s+исключением|но\s+не|а\s+не)\b"
)

ANAPHORA_RE = re.compile(
    r"(?iu)(?:\b(?:эти|этот|эта|это|такой|такая|такое|такие|первое|второе|"
    r"третье|последнее)\b|(?:^|\s)а\s+(?:ещё|еще|в|на|что|какие|если|сколько)\b)"
)

OOS_RE = re.compile(
    r"(?iu)\b(?:"
    r"напиши\s+(?:код|программ\w*|стих\w*|текст\w*|сочинени\w*|эссе|письм\w*)|"
    r"сочини\s+(?:стих\w*|рассказ\w*|истори\w*)|"
    r"переведи\s+|реши\s+(?:задач\w*|уравнен\w*|пример\w*)|"
    r"расскажи\s+(?:анекдот\w*|шутк\w*|истори\w*|сказк\w*)|"
    r"(?:python|javascript|java|go|sql)\s+код"
    r")\b"
)

ARTICLE_RE = re.compile(
    r"(?iu)\b(?:как\s+(?:оформить|записаться|зарегистрироваться|подать|получить|"
    r"узнать|правильн\w*|стать)|каков\w*\s+порядок|"
    r"правил\w*\s+(?:записи|оформления|участия|регистрации)|инструкци\w*|"
    r"порядок\s+действий)\b"
)

RECOMMENDATION_RE = re.compile(
    r"(?iu)(?:порекомендуй\w*|посоветуй\w*|подбери\w*|что\s+выбрать|"
    r"куда\s+(?:пойти|сходить)|найди\w*|покажи\w*|какие\s+есть|ищу|"
    r"хочу|мне\s+нравится|мне\s+интересн\w*|люблю)"
)

IMPLICIT_PREFERENCES_RE = re.compile(
    r"(?iu)(?:что-нибудь|что-то|что\s+мне\s+подойд[её]т|что\s+выбрать|"
    r"чем\s+заняться|интересн\w*|по\s+душе|на\s+выходн\w*|"
    r"мне\s+нравится|мне\s+интересн\w*|люблю)"
)

FIRST_PERSON_RE = re.compile(
    r"(?iu)\b(?:я|мне|меня|мой|моя|мои|хочу|люблю|нравится|интересн\w*)\b"
)

DOMAIN_TOPIC_RE = re.compile(
    r"(?iu)(?:юрид\w*|юрист\w*|юрисконсульт\w*|правов\w*|карьер\w*|професс\w*|"
    r"профориентац\w*|финанс\w*|бюджет\w*|накоплен\w*|инвестиц\w*|программ\w*|"
    r"программист\w*|scratch|python|робот\w*|робототехник\w*|математ\w*|егэ|кров\w*|донор\w*|животн\w*|"
    r"приют\w*|собак\w*|кош\w*|пожил\w*|престарел\w*|дет\w*|реб[её]н\w*|"
    r"школьник\w*|подрост\w*|студент\w*|эко\w*|эколог\w*|природ\w*|субботник\w*|"
    r"уборк\w*|посад\w*|саженц\w*|дерев\w*|цвет\w*|клумб\w*|сквер\w*|двор\w*|"
    r"благоустр\w*|озеленен\w*|переработк\w*|мусор\w*|макулатур\w*|"
    r"батарейк\w*|пластик\w*|фестивал\w*|концерт\w*|праздник\w*|спорт\w*|"
    r"забег\w*|лагер\w*|ярмарк\w*|пикник\w*|вещ\w*|продукт\w*|продовольствен\w*|"
    r"благотворит\w*|"
    r"лекц\w*|курс\w*|обучен\w*|образова\w*|компьютер\w*|грамотност\w*|"
    r"экскурси\w*|книжн\w*|безопасн\w*|пдд|переход\w*|музык\w*|событ\w*|"
    r"волонт[её]р\w*|мероприят\w*)"
)


@dataclass
class IntentFeatures:
    """Elementary, rule-extracted features of a user query."""

    query: str
    tags: List[str] = field(default_factory=list)
    has_exclusions: bool = False
    has_anaphora: bool = False
    has_history: bool = False
    has_first_person_interest: bool = False
    explicit_topic: bool = False
    oos_signal: bool = False
    article_signal: bool = False
    recommendation_signal: bool = False
    implicit_preferences_signal: bool = False

    @property
    def needs_llm_fallback(self) -> bool:
        """True when rules have no confident signal and LLM may refine the intent."""
        if self.oos_signal:
            return False
        if self.tags or self.has_exclusions or self.has_anaphora:
            return False
        if self.explicit_topic or self.article_signal:
            return False
        return True


def _match_tags(text: str) -> List[str]:
    tags: List[str] = []
    for code, pattern in TAG_PATTERNS:
        if pattern.search(text) and code not in tags:
            tags.append(code)
    # Donor queries sometimes mention a place like "спортивный центр" or "офис";
    # blood donation is the dominant narrow category.
    if "tag_don_1" in tags and re.search(r"(?iu)(донор\w*|кров\w*)", text):
        return ["tag_don_1"]
    return tags


def extract_intent_features(
    query: str,
    history: Optional[Sequence[tuple[str, str]]] = None,
) -> IntentFeatures:
    """Extract deterministic elementary features from a user query."""
    text = (query or "").strip()
    tags = _match_tags(text)
    has_exclusions = bool(EXCLUSIONS_RE.search(text))
    has_anaphora = bool(ANAPHORA_RE.search(text))
    has_history = bool(history)
    explicit_topic = bool(tags) or bool(DOMAIN_TOPIC_RE.search(text))

    return IntentFeatures(
        query=text,
        tags=tags,
        has_exclusions=has_exclusions,
        has_anaphora=has_anaphora,
        has_history=has_history,
        has_first_person_interest=bool(FIRST_PERSON_RE.search(text)),
        explicit_topic=explicit_topic,
        oos_signal=bool(OOS_RE.search(text)),
        article_signal=bool(ARTICLE_RE.search(text)),
        recommendation_signal=bool(RECOMMENDATION_RE.search(text)),
        implicit_preferences_signal=bool(IMPLICIT_PREFERENCES_RE.search(text)),
    )
