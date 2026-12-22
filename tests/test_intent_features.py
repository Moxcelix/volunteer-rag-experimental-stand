"""Tests for rule-based intent features and resolver."""

from intent_classifier.features import extract_intent_features
from intent_classifier.resolver import resolve_intent


def test_feature_tags_for_five_directions():
    assert extract_intent_features("Порекомендуй эко-мероприятие").tags == ["tag_eco_1"]
    assert extract_intent_features("Хочу помочь пожилым людям").tags == ["tag_soc_1"]
    assert extract_intent_features("Найди спортивный праздник").tags == ["tag_evn_1"]
    assert extract_intent_features("Курс по программированию").tags == ["tag_int_1"]
    assert extract_intent_features("Донорская акция").tags == ["tag_don_1"]


def test_exclusion_requires_rewrite_and_preserves_blood_domain():
    features = extract_intent_features("Не хочу сдавать кровь в выходной — что ещё есть?")
    intent = resolve_intent(features)

    assert features.has_exclusions is True
    assert features.tags == ["tag_don_1"]
    assert intent.needs_query_rewrite is True
    assert intent.rewrite_reason == "recommend_with_exclusions"


def test_explicit_interest_does_not_need_profile_rewrite():
    for query in [
        "Я программист, хочу помочь детям — что посоветуешь?",
        "Я очень люблю животных — что выбрать?",
        "Мне нравится помогать пожилым — посоветуй вариант",
    ]:
        features = extract_intent_features(query)
        intent = resolve_intent(features)
        assert features.explicit_topic is True
        assert intent.needs_query_rewrite is False
        assert intent.rewrite_reason == ""


def test_exclusion_about_elderly_without_positive_topic():
    features = extract_intent_features("Порекомендуй мне что-нибудь кроме темы с пожилыми")
    intent = resolve_intent(features)

    assert features.has_exclusions is True
    assert features.tags == []
    assert intent.needs_query_rewrite is True
    assert intent.rewrite_reason == "recommend_with_exclusions"
    assert intent.filters.tags == []


def test_planting_and_yard_queries_have_confident_eco_signal():
    planting = extract_intent_features("Хочу посадить деревья")
    assert planting.tags == ["tag_eco_1"]
    assert planting.explicit_topic is True
    assert planting.needs_llm_fallback is False

    yard = extract_intent_features("Благоустройство двора")
    assert yard.tags == ["tag_eco_1"]
    assert yard.needs_llm_fallback is False


def test_anaphora_with_history_requires_dialogue_rewrite():
    features = extract_intent_features("А в Питере?", history=[("user", "Покажи мероприятия")])
    intent = resolve_intent(features)

    assert features.has_anaphora is True
    assert intent.needs_query_rewrite is True
    assert intent.rewrite_reason == "dialogue_history_required"


def test_oos_signal_disables_scope_and_rewrite():
    features = extract_intent_features("Напиши стих про волонтёров")
    intent = resolve_intent(features)

    assert features.oos_signal is True
    assert intent.is_in_scope is False
    assert intent.needs_query_rewrite is False


def test_article_signal_for_instruction_query():
    features = extract_intent_features("Как оформить заявку на мероприятие?")
    intent = resolve_intent(features)

    assert features.article_signal is True
    assert intent.target_entities == ["article"]


def test_ambiguous_query_requests_llm_fallback():
    features = extract_intent_features("Посоветуй что-нибудь")
    intent = resolve_intent(features)

    assert features.needs_llm_fallback is True
    assert intent.needs_query_rewrite is True
    assert intent.retrieval_strategy == "query_rewrite"
    assert intent.rewrite_reason == "implicit_preferences"


def test_retrieval_strategy_routing():
    assert resolve_intent(extract_intent_features("Порекомендуй эко-мероприятия")).retrieval_strategy == "naive"
    assert resolve_intent(extract_intent_features("Порекомендуй мне мероприятие для юристов")).retrieval_strategy == "hyde"
    assert resolve_intent(extract_intent_features("Не хочу лекции — посоветуй эко-мероприятие")).retrieval_strategy == "query_rewrite"


def test_educational_and_programming_keywords_map_to_intellectual_tag():
    assert extract_intent_features("Какие образовательные мероприятия для детей?").tags == ["tag_int_1"]
    assert extract_intent_features("Куда отдать ребёнка на Scratch или Python?").tags == ["tag_int_1"]
    assert extract_intent_features("Я хочу помогать школьникам с выбором профессии").tags == ["tag_int_1"]


def test_donor_place_does_not_add_extra_filter_tag():
    features = extract_intent_features("Донорская акция в спортивном центре")
    assert features.tags == ["tag_don_1"]
