"""User profile module — interests and free-form "about" text."""

from .models import UserProfile
from .storage import ProfileStore

__all__ = ["ProfileStore", "UserProfile"]
