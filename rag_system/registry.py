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
        "title": "Modular RAG",
        "description": "Классификация намерения → анализ → rewrite → поиск → LLM",
    },
]

RAG_TYPE_IDS = {item["id"] for item in RAG_TYPE_INFO}
