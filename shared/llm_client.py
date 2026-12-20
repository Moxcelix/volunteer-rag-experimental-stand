"""Shared helpers for calling cloud.ru models via the OpenAI-compatible API."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

CLOUD_API_BASE_URL = "https://foundation-models.api.cloud.ru/v1"
DEFAULT_CHAT_MODEL = "GigaChat/GigaChat-4-708B-A41"
DEFAULT_EMBEDDING_MODEL = "ai-sage/Giga-Embeddings-instruct-3B"


@dataclass
class TokenUsage:
    """Accumulates token usage across all LLM/embedding calls of one user query."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    embedding_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    embedding_calls: int = 0

    def add_chat_response(self, response: Any) -> None:
        prompt, completion, total = extract_chat_usage(response)
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total

    def add_embedding_response(self, response: Any) -> None:
        total = extract_embedding_usage(response)
        self.embedding_tokens += total
        self.total_tokens += total

    def to_dict(self) -> Dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "embedding_tokens": self.embedding_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.llm_calls,
            "embedding_calls": self.embedding_calls,
        }


def _usage_field(usage: Any, *names: str) -> int:
    """Read the first available numeric field from an OpenAI usage object/dict."""
    if usage is None:
        return 0
    if isinstance(usage, dict):
        for name in names:
            value = usage.get(name)
            if value is not None:
                return int(value)
        return 0
    for name in names:
        value = getattr(usage, name, None)
        if value is not None:
            return int(value)
    return 0


def _get_usage(response: Any) -> Any:
    if isinstance(response, dict):
        return response.get("usage")
    return getattr(response, "usage", None)


def extract_chat_usage(response: Any) -> tuple[int, int, int]:
    """Return (prompt_tokens, completion_tokens, total_tokens) for a chat response."""
    usage = _get_usage(response)
    prompt = _usage_field(usage, "prompt_tokens", "input_tokens")
    completion = _usage_field(usage, "completion_tokens", "output_tokens")
    total = _usage_field(usage, "total_tokens")
    if total == 0 and (prompt or completion):
        total = prompt + completion
    return prompt, completion, total


def extract_embedding_usage(response: Any) -> int:
    """Return total embedding tokens for an embeddings response."""
    usage = _get_usage(response)
    total = _usage_field(usage, "total_tokens")
    if total:
        return total
    return _usage_field(usage, "prompt_tokens", "input_tokens")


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
    usage: Optional[TokenUsage] = None,
) -> str:
    """Run a single system+user chat completion and return the raw text."""
    if usage is not None:
        usage.llm_calls += 1
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if usage is not None:
        usage.add_chat_response(response)
    if not response or not response.choices:
        return ""
    return response.choices[0].message.content or ""

