"""Tests for Modular RAG v3: constraints extraction, prompt assembler, registry, pipeline fallback."""

from __future__ import annotations

from rag_system.constraints import extract_constraints
from rag_system.prompt_assembler import assemble_rewrite_prompt
from rag_system.registry import RAG_TYPE_IDS, RAG_TYPE_INFO


def test_extract_constraints_exclusion_removes_sport_triggers():
    constraints = extract_constraints(
        "Порекомендуй мероприятия для детей, но без спорта",
        history=None,
        profile=None,
    )
    assert constraints["core_intent"] == "найти волонтёрское мероприятие"
    assert constraints["needs_rewrite"] is True
    assert constraints["style"] == "exclusion"
    assert any("спорт" in trigger for trigger in constraints["trigger_words"]), constraints["trigger_words"]
    assert any("спорт" in neg for neg in constraints["negative_constraints"]), constraints["negative_constraints"]
    assert any("творческ" in alt for alt in constraints["positive_alternatives"]), constraints["positive_alternatives"]


def test_extract_constraints_simple_direct_query_no_rewrite():
    constraints = extract_constraints("Эко-мероприятия и субботники", history=None, profile=None)
    assert constraints["style"] == "naive"
    assert constraints["needs_rewrite"] is False
    assert "tag_eco_1" in constraints["positive_constraints"] or any("эко" in p for p in constraints["positive_constraints"])


def test_extract_constraints_anaphora_needs_rewrite_with_history():
    history = [("user", "Какие есть эко-мероприятия?"), ("assistant", "Субботник и посадка деревьев.")]
    constraints = extract_constraints("А первое — куда идти?", history=history, profile=None)
    assert constraints["style"] == "anaphora"
    assert constraints["needs_rewrite"] is True


def test_extract_constraints_implicit_with_profile():
    constraints = extract_constraints(
        "Что-нибудь интересное",
        history=None,
        profile={"interests": ["tag_eco_1", "tag_soc_1"], "about": "люблю природу"},
    )
    assert constraints["style"] == "implicit"
    assert constraints["needs_rewrite"] is True
    assert any("эко" in p or "tag_eco_1" in p for p in constraints["positive_constraints"])


def test_assemble_rewrite_prompt_exclusion_forbids_triggers_and_orders_alternatives():
    constraints = extract_constraints("Эко-мероприятие, кроме уборки территории", history=None, profile=None)
    prompt = assemble_rewrite_prompt(constraints)
    assert "исключает" in prompt or "исключа" in prompt
    assert "уборк" in prompt or "уборк" in prompt.lower() or "террит" in prompt
    assert "ПОЗИТИВН" in prompt.upper() or "позитивн" in prompt.lower()
    assert "ТОЛЬКО" in prompt.upper()


def test_assemble_rewrite_prompt_anaphora_mentions_history():
    constraints = extract_constraints("А первое — куда идти?", history=[("user", "x"), ("assistant", "y")], profile=None)
    prompt = assemble_rewrite_prompt(constraints)
    assert "История диалога" in prompt or "истори" in prompt.lower()


def test_assemble_rewrite_prompt_implicit_uses_profile():
    constraints = extract_constraints("Что-нибудь интересное", history=None, profile={"interests": ["tag_eco_1"]})
    prompt = assemble_rewrite_prompt(constraints)
    assert "интерес" in prompt.lower()


def test_registry_contains_modular_v3():
    assert "modular_v3" in RAG_TYPE_IDS
    info = next(item for item in RAG_TYPE_INFO if item["id"] == "modular_v3")
    assert "v3" in info["title"].lower() or "v3" in info["description"].lower()


def test_pipeline_v3_fallback_without_rewriter_keeps_original_query():
    from rag_system.pipeline_v3 import RagPipelineV3

    pipeline = RagPipelineV3(api_key=None, embedding_client=None, event_store=None, vector_store=None)
    result = pipeline.run("Дети и спорт без спорта", history=None, top_k=5, usage=None, profile=None)
    assert result["rag_type"] == "modular_v3"
    assert result["rewritten_query"] == "Дети и спорт без спорта"
    assert result["retrieval_queries"] == ["Дети и спорт без спорта"]
    assert result["retrieval_strategy"] == "naive"
    assert result["constraints"]["needs_rewrite"] is True or result["constraints"]["style"] in {"exclusion", "naive"}