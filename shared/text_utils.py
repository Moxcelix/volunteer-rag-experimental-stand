"""Small text helpers shared by LLM-powered components."""

from __future__ import annotations

from typing import Sequence


def strip_code_fences(raw: str) -> str:
    """Strip surrounding markdown code fences (```json ... ```) if present."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            cleaned = "\n".join(lines[1:-1])
    return cleaned


def format_dialogue_history(history: Sequence[tuple[str, str]]) -> str:
    """Format (role, content) pairs as one 'role: content' line per message."""
    return "\n".join(f"{role}: {content}" for role, content in history)
