"""
Modular RAG system for Volunteer platform.

Architecture:
  User Query → IntentClassifier → IntentAnalyzer → QueryRewriter
      → Retriever (Qdrant events + mock articles/projects)
      → ResponseGenerator (LLM → JSON: text + event_ids)
"""

from .pipeline import RagPipeline
from .schemas import RagResponse

__all__ = ["RagPipeline", "RagResponse"]
