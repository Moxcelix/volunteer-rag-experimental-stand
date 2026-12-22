"""Persistent storage for multiple benchmark datasets."""

from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
import threading
from typing import List, Optional

from shared.json_store import JsonFileStore

from .models import Benchmark, BenchmarkCase

logger = logging.getLogger(__name__)


class BenchmarkStore(JsonFileStore[Benchmark]):
    """Stores multiple benchmarks plus the active benchmark id (JSON files)."""

    model = Benchmark
    entity_name = "benchmarks"

    def __init__(self, data_path: str, state_path: Optional[str] = None) -> None:
        self._lock = threading.RLock()
        super().__init__(data_path)
        self._state_path = (
            Path(state_path)
            if state_path
            else self._data_path.with_name(self._data_path.stem + "_state.json")
        )
        self._active_id: Optional[str] = self._load_active_id()

    # -- active selection ---------------------------------------------------

    def _load_active_id(self) -> Optional[str]:
        if not self._state_path.exists():
            return None
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            active_id = data.get("active_id")
            return str(active_id) if active_id else None
        except Exception:
            logger.exception("Failed to load benchmark state file")
            return None

    def _save_active_id(self) -> None:
        self._state_path.write_text(
            json.dumps({"active_id": self._active_id}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_active_id(self) -> Optional[str]:
        with self._lock:
            return self._active_id

    def get_active(self) -> Optional[Benchmark]:
        with self._lock:
            if not self._active_id:
                return None
            return self._items.get(self._active_id)

    def set_active(self, benchmark_id: str) -> Optional[Benchmark]:
        with self._lock:
            benchmark = self._items.get(benchmark_id)
            if benchmark is None:
                return None
            self._active_id = benchmark_id
            self._save_active_id()
            return benchmark

    # -- CRUD ---------------------------------------------------------------

    def create_benchmark(self, name: str, cases: List[BenchmarkCase]) -> Benchmark:
        with self._lock:
            benchmark = Benchmark(name=name, cases=list(cases))
            self._items[benchmark.id] = benchmark
            self._save()
        logger.info("Created benchmark %s (%d cases)", benchmark.id, len(cases))
        return benchmark

    def get_benchmark(self, benchmark_id: str) -> Optional[Benchmark]:
        with self._lock:
            return self._items.get(benchmark_id)

    def list_benchmarks(self) -> List[Benchmark]:
        with self._lock:
            return sorted(
                self._items.values(),
                key=lambda item: item.updated_at,
                reverse=True,
            )

    def update_cases(
        self,
        benchmark_id: str,
        cases: List[BenchmarkCase],
    ) -> Optional[Benchmark]:
        with self._lock:
            benchmark = self._items.get(benchmark_id)
            if benchmark is None:
                return None
            benchmark.cases = list(cases)
            benchmark.updated_at = datetime.now()
            self._save()
            return benchmark

    def delete_benchmark(self, benchmark_id: str) -> bool:
        with self._lock:
            if benchmark_id not in self._items:
                return False
            del self._items[benchmark_id]
            if self._active_id == benchmark_id:
                self._active_id = None
                self._save_active_id()
            self._save()
            return True
