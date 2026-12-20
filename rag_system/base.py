"""Common interface for selectable RAG pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from shared.llm_client import TokenUsage


class BaseRagPipeline(ABC):
    """Contract shared by all RAG mechanisms (naive, modular, future ones)."""

    rag_type: str = ""

    @abstractmethod
    def run(
        self,
        query: str,
        history: Optional[List[tuple[str, str]]] = None,
        top_k: int = 5,
        usage: Optional[TokenUsage] = None,
        profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Run the pipeline for a single user query.

        Implementations must record all LLM/embedding token usage into the
        provided ``usage`` tracker (or a local one when it is None) and include
        ``token_usage`` and ``rag_type`` keys in the returned dict.

        ``profile`` is an optional user profile dict:
        ``{"interests": ["Экологическое", ...], "about": "..."}``.
        """
        raise NotImplementedError
