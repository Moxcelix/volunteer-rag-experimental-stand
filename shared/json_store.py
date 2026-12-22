"""Generic in-memory store of pydantic models backed by a JSON file."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Generic, List, Optional, Type, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class JsonFileStore(Generic[T]):
    """
    Base class for in-memory collections persisted to a JSON file.

    Subclasses set ``model`` (pydantic model with ``id`` plus ``to_dict`` /
    ``from_dict`` methods) and ``entity_name`` (used in log messages).
    """

    model: Type[T]
    entity_name: str = "items"

    def __init__(self, data_path: str) -> None:
        self._items: Dict[str, T] = {}
        self._data_path = Path(data_path)
        self._load()

    # -- persistence --------------------------------------------------------

    def _load(self) -> None:
        if not self._data_path.exists():
            logger.info("No existing %s file, starting empty.", self.entity_name)
            return
        try:
            data = json.loads(self._data_path.read_text(encoding="utf-8"))
            for raw_item in data:
                item = self.model.from_dict(raw_item)
                self._items[item.id] = item
            logger.info(
                "Loaded %d %s from %s",
                len(self._items),
                self.entity_name,
                self._data_path,
            )
        except Exception:
            logger.exception("Failed to load %s file, starting empty.", self.entity_name)
            self._items = {}

    def _save(self) -> None:
        data = [item.to_dict() for item in self._items.values()]
        self._data_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # -- shared read API ----------------------------------------------------

    def get_by_id(self, item_id: str) -> Optional[T]:
        return self._items.get(item_id)

    def get_all(self) -> List[T]:
        return list(self._items.values())

    def count(self) -> int:
        return len(self._items)
