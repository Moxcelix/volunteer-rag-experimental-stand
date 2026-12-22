"""Metadata for selectable RAG pipelines (used by API and UI)."""

from __future__ import annotations

RAG_TYPE_INFO = [
    {
        "id": "naive",
        "title": "Naive RAG",
        "description": "Запрос → эмбеддинг → векторный поиск → LLM (без классификации намерения)",
    },
    {
        "id": "modular",
        "title": "Modular RAG (v1)",
        "description": "Классификация намерения → анализ → rewrite → поиск → LLM",
    },
    {
        "id": "modular_v2",
        "title": "Modular RAG v2",
        "description": "Классификация намерения → naive / HyDE / query-rewriting → поиск → LLM",
    },
    {
        "id": "modular_v3",
        "title": "Modular RAG v3",
        "description": "Эвристическая сборка промпта → один строгий LLM-реврайт (max_tokens=100) → векторный поиск по «чистому» запросу + fallback на оригинал → LLM",
    },
]

RAG_TYPE_IDS = {item["id"] for item in RAG_TYPE_INFO}
