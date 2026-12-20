"""
Modular RAG system for Volunteer platform.

Architecture:
  User Query → IntentClassifier → IntentAnalyzer → QueryRewriter
      → Retriever (Qdrant events + mock articles/projects)
      → ResponseGenerator (LLM → JSON: text + event_ids)

Also provides NaiveRagPipeline (query → embedding → search → LLM)
and pipeline metadata for UI-level RAG selection.
"""

from .base import BaseRagPipeline
from .naive_pipeline import NaiveRagPipeline
from .pipeline import RagPipeline
from .registry import RAG_TYPE_IDS, RAG_TYPE_INFO
from .schemas import RagResponse

__all__ = [
    "BaseRagPipeline",
    "NaiveRagPipeline",
    "RAG_TYPE_IDS",
    "RAG_TYPE_INFO",
    "RagPipeline",
    "RagResponse",
]
