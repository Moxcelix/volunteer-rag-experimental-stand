"""Shared infrastructure used across the RAG modules."""

from .json_store import JsonFileStore
from .llm_client import (
    CLOUD_API_BASE_URL,
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    TokenUsage,
    build_cloud_client,
    chat_completion,
)
from .text_utils import format_dialogue_history, strip_code_fences

__all__ = [
    "CLOUD_API_BASE_URL",
    "DEFAULT_CHAT_MODEL",
    "DEFAULT_EMBEDDING_MODEL",
    "JsonFileStore",
    "TokenUsage",
    "build_cloud_client",
    "chat_completion",
    "format_dialogue_history",
    "strip_code_fences",
]
