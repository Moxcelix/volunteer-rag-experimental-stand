"""JSON persistence for the single user profile."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from .models import UserProfile

logger = logging.getLogger(__name__)


class ProfileStore:
    """Single-user profile stored as one JSON object on disk."""

    def __init__(self, data_path: str = "profile_data.json") -> None:
        self._data_path = Path(data_path)
        self._lock = threading.RLock()
        self._profile = UserProfile()
        self._load()

    def _load(self) -> None:
        if not self._data_path.exists():
            logger.info("No existing profile file, starting with empty profile.")
            return
        try:
            data = json.loads(self._data_path.read_text(encoding="utf-8"))
            self._profile = UserProfile.from_dict(data)
            logger.info("Loaded user profile from %s", self._data_path)
        except Exception:
            logger.exception("Failed to load profile file, starting with empty profile.")
            self._profile = UserProfile()

    def _save(self) -> None:
        self._data_path.write_text(
            json.dumps(self._profile.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get(self) -> UserProfile:
        with self._lock:
            return self._profile

    def update(self, profile: UserProfile) -> UserProfile:
        with self._lock:
            self._profile = profile
            self._save()
            logger.info("User profile updated")
            return self._profile

    def prompt_profile(self) -> dict:
        """Profile dict with interest labels ready for RAG prompts."""
        with self._lock:
            return self._profile.to_prompt_dict()
