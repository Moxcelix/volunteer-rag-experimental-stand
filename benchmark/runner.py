"""Background benchmark runner with progress tracking and per-row results."""

from __future__ import annotations

from datetime import datetime
import logging
import threading
from typing import Any, Callable, Dict, List, Optional

from rag_system.base import BaseRagPipeline
from shared.llm_client import TokenUsage

from .metrics import build_row, compute_metrics
from .models import BenchmarkCase

logger = logging.getLogger(__name__)


class BenchmarkError(Exception):
    """Base error for benchmark operations (carries an HTTP status code)."""

    status_code = 400


class BenchmarkNotLoadedError(BenchmarkError):
    status_code = 422


class BenchmarkAlreadyRunningError(BenchmarkError):
    status_code = 409


def _now_iso() -> str:
    return datetime.now().isoformat()


def _idle_run_state() -> Dict[str, Any]:
    return {
        "status": "idle",
        "rag_type": None,
        "total": 0,
        "completed": 0,
        "progress": 0.0,
        "started_at": None,
        "finished_at": None,
        "error": None,
        "metrics": None,
        "results": [],
    }


class BenchmarkRunner:
    """Stores the loaded benchmark and runs it against a selected RAG pipeline."""

    def __init__(
        self,
        pipelines: Dict[str, BaseRagPipeline],
        top_k: int = 5,
        profile_provider: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
    ) -> None:
        self._pipelines = pipelines
        self._top_k = top_k
        self._profile_provider = profile_provider
        self._lock = threading.RLock()
        self._cases: List[BenchmarkCase] = []
        self._name: Optional[str] = None
        self._run: Dict[str, Any] = _idle_run_state()

    # -- benchmark dataset --------------------------------------------------

    def load(self, cases: List[BenchmarkCase], name: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if self._run["status"] == "running":
                raise BenchmarkAlreadyRunningError(
                    "Cannot replace benchmark while a run is in progress"
                )
            self._cases = list(cases)
            self._name = name
            self._run = _idle_run_state()
        logger.info("Benchmark loaded: %d cases (%s)", len(cases), name)
        return self.benchmark_snapshot()

    def benchmark_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "loaded": bool(self._cases),
                "name": self._name,
                "total": len(self._cases),
                "cases": [case.model_dump() for case in self._cases],
            }

    # -- run state ----------------------------------------------------------

    def run_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                **self._run,
                "results": [dict(row) for row in self._run["results"]],
            }

    def start(self, rag_type: str) -> Dict[str, Any]:
        """Start a benchmark run in a background thread and return initial state."""
        with self._lock:
            self._prepare_run(rag_type)
            cases = list(self._cases)
        thread = threading.Thread(
            target=self._run_cases,
            args=(rag_type, cases),
            daemon=True,
        )
        thread.start()
        return self.run_snapshot()

    def run_sync(self, rag_type: str) -> Dict[str, Any]:
        """Run benchmark synchronously and return the final state (tests/CLI)."""
        with self._lock:
            self._prepare_run(rag_type)
            cases = list(self._cases)
        self._run_cases(rag_type, cases)
        return self.run_snapshot()

    def _prepare_run(self, rag_type: str) -> None:
        if rag_type not in self._pipelines:
            raise BenchmarkError(f"Unknown rag_type: {rag_type}")
        if not self._cases:
            raise BenchmarkNotLoadedError("Benchmark is not loaded")
        if self._run["status"] == "running":
            raise BenchmarkAlreadyRunningError("Benchmark run is already in progress")
        self._run = {
            "status": "running",
            "rag_type": rag_type,
            "total": len(self._cases),
            "completed": 0,
            "progress": 0.0,
            "started_at": _now_iso(),
            "finished_at": None,
            "error": None,
            "metrics": None,
            "results": [],
        }

    def _run_cases(self, rag_type: str, cases: List[BenchmarkCase]) -> None:
        pipeline = self._pipelines[rag_type]
        profile: Optional[Dict[str, Any]] = None
        if self._profile_provider is not None:
            try:
                profile = self._profile_provider()
            except Exception:
                logger.exception("Failed to resolve user profile for benchmark")
        try:
            for index, case in enumerate(cases, start=1):
                row = self._run_case(pipeline, index, case, profile)
                with self._lock:
                    self._run["results"].append(row)
                    self._run["completed"] = index
                    self._run["progress"] = round(index / len(cases), 4) if cases else 1.0
            with self._lock:
                self._run["metrics"] = compute_metrics(self._run["results"])
                self._run["status"] = "completed"
                self._run["progress"] = 1.0
                self._run["finished_at"] = _now_iso()
        except Exception as exc:
            logger.exception("Benchmark run failed")
            with self._lock:
                self._run["status"] = "failed"
                self._run["error"] = str(exc)
                self._run["finished_at"] = _now_iso()
                if self._run["results"]:
                    self._run["metrics"] = compute_metrics(self._run["results"])

    def _run_case(
        self,
        pipeline: BaseRagPipeline,
        index: int,
        case: BenchmarkCase,
        profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        tracker = TokenUsage()
        try:
            result = pipeline.run(
                query=case.query,
                history=None,
                top_k=self._top_k,
                usage=tracker,
                profile=profile,
            )
            response = result.get("response") or {}
            token_usage = result.get("token_usage") or tracker.to_dict()
            error = None
        except Exception as exc:
            logger.exception("Benchmark case %d failed: %s", index, case.query[:80])
            response = {"text": f"ERROR: {exc}", "events": []}
            token_usage = tracker.to_dict()
            error = str(exc)

        return build_row(
            index=index,
            query=case.query,
            expected_event_ids=case.expected_event_ids,
            response=response,
            token_usage=token_usage,
            error=error,
        )
