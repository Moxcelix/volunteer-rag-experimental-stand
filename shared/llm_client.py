"""Shared helpers for calling cloud.ru models via the OpenAI-compatible API."""

from __future__ import annotations

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

CLOUD_API_BASE_URL = "https://foundation-models.api.cloud.ru/v1"
DEFAULT_CHAT_MODEL = "GigaChat/GigaChat-4-708B-A41"
DEFAULT_EMBEDDING_MODEL = "ai-sage/Giga-Embeddings-instruct-3B"


def build_cloud_client(api_key: Optional[str] = None, component: str = "LLM"):
    """
    Create an OpenAI-compatible client for cloud.ru.

    Returns None when the openai SDK is missing or no API key is configured,
    so callers can degrade gracefully (mock mode / fallback responses).
    """
    try:
        from openai import OpenAI
    except ImportError:  # pragma: no cover
        logger.warning("openai SDK not installed. %s disabled.", component)
        return None

    key = api_key or os.getenv("CLOUD_API_KEY")
    if not key:
        logger.warning("No CLOUD_API_KEY set. %s disabled.", component)
        return None

    return OpenAI(api_key=key, base_url=CLOUD_API_BASE_URL)


def chat_completion(
    client,
    *,
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_CHAT_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 2500,
) -> str:
    """Run a single system+user chat completion and return the raw text."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if not response or not response.choices:
        return ""
    return response.choices[0].message.content or ""
