"""
Intent Classifier module for Volunteer RAG System.
Provides intent classification via GigaChat API.
"""

from .intent import CompositeUserIntent, IntentClassificationResult
from .classifier import GigaChatIntentClassifier

__all__ = ["CompositeUserIntent", "IntentClassificationResult", "GigaChatIntentClassifier"]
