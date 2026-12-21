"""
Intent Classifier module for Volunteer RAG System.
Provides rules-first intent classification with optional LLM fallback.
"""

from .features import IntentFeatures, extract_intent_features
from .intent import CompositeUserIntent, IntentClassificationResult
from .resolver import IntentResolver, resolve_intent
from .classifier import GigaChatIntentClassifier

__all__ = [
    "CompositeUserIntent",
    "GigaChatIntentClassifier",
    "IntentClassificationResult",
    "IntentFeatures",
    "IntentResolver",
    "extract_intent_features",
    "resolve_intent",
]
