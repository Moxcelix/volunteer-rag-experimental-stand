"""Tests for benchmark models, metrics and runner."""

import json
from pathlib import Path

import pytest

from benchmark import (
    BENCHMARK_TEMPLATE,
    BenchmarkAlreadyRunningError,
    BenchmarkCase,
    BenchmarkError,
    BenchmarkNotLoadedError,
    BenchmarkRunner,
    BenchmarkStore,
    apply_case_feedback,
    benchmark_results_to_csv,
    build_row,
    compute_metrics,
    extract_event_ids,
    parse_benchmark_cases,
)
from pydantic import ValidationError

UUID1 = "11111111-1111-1111-1111-111111111111"
UUID2 = "22222222-2222-2222-2222-222222222222"
UUID3 = "33333333-3333-3333-3333-333333333333"


class FakePipeline:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def run(self, query, history=None, top_k=5, usage=None, profile=None):
        self.calls.append(query)
        response = self.responses[query]
        if usage is not None:
            usage.llm_calls += 1
            usage.prompt_tokens += 100
            usage.completion_tokens += 20
            usage.total_tokens += 120
        return {
            "response": response,
            "token_usage": usage.to_dict() if usage else None,
        }


def test_extract_event_ids_from_events_and_text():
    response = {"events": [UUID1, UUID1, "  "], "text": f"Подходит {UUID2} и снова {UUID1}"}

    assert extract_event_ids(response) == [UUID1, UUID2]


def test_build_row_splits_relevant_and_irrelevant():
    row = build_row(
        index=1,
        query="q",
        expected_event_ids=[UUID1, UUID2],
        excluded_event_ids=[UUID3],
        response={"events": [UUID1, UUID3, "unknown-id"], "text": "ok"},
    )

    assert row["predicted_event_ids"] == [UUID1, UUID3, "unknown-id"]
    assert row["relevant_event_ids"] == [UUID1]
    assert row["irrelevant_event_ids"] == [UUID3]
    assert row["unknown_event_ids"] == ["unknown-id"]
    assert row["excluded_event_ids"] == [UUID3]
    assert row["answer"] == "ok"
    assert row["tokens"]["total_tokens"] == 0


def test_compute_metrics_micro_precision_and_tokens():
    rows = [
        {
            "predicted_event_ids": ["a", "b"],
            "relevant_event_ids": ["a"],
            "irrelevant_event_ids": ["b"],
            "error": None,
            "tokens": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "embedding_tokens": 5,
                "total_tokens": 125,
                "llm_calls": 2,
                "embedding_calls": 1,
            },
        },
        {
            "predicted_event_ids": ["c"],
            "relevant_event_ids": ["c"],
            "irrelevant_event_ids": [],
            "error": None,
            "tokens": {
                "prompt_tokens": 50,
                "completion_tokens": 10,
                "embedding_tokens": 5,
                "total_tokens": 65,
                "llm_calls": 1,
                "embedding_calls": 1,
            },
        },
    ]

    metrics = compute_metrics(rows)

    assert metrics["total_predicted_ids"] == 3
    assert metrics["total_relevant_ids"] == 2
    assert metrics["total_irrelevant_ids"] == 1
    assert metrics["micro_precision"] == round(2 / 3, 4)
    assert metrics["total_tokens"] == 190
    assert metrics["avg_tokens_per_query"] == 95.0
    assert metrics["total_llm_calls"] == 3
    assert metrics["avg_llm_calls_per_query"] == 1.5


def test_compute_metrics_empty_and_errors():
    assert compute_metrics([])["micro_precision"] == 0.0

    rows = [
        {
            "predicted_event_ids": [],
            "relevant_event_ids": [],
            "irrelevant_event_ids": [],
            "error": "boom",
            "tokens": {},
        }
    ]
    metrics = compute_metrics(rows)

    assert metrics["queries_total"] == 1
    assert metrics["queries_with_errors"] == 1
    assert metrics["micro_precision"] == 0.0
    assert metrics["total_tokens"] == 0


def test_parse_benchmark_cases():
    cases, errors = parse_benchmark_cases([
        {"query": "  найди мероприятия  ", "expected_event_ids": [UUID1, UUID1, " "]},
        {"query": ""},
    ])

    assert len(cases) == 1
    assert cases[0].query == "найди мероприятия"
    assert cases[0].expected_event_ids == [UUID1]
    assert len(errors) == 1
    assert errors[0]["row"] == 2

    with pytest.raises(ValueError):
        parse_benchmark_cases({"query": "x"})


def test_benchmark_runner_success_and_metrics():
    responses = {
        "запрос 1": {"text": "ok", "events": [UUID1], "intent_detected": True},
        "запрос 2": {"text": f"найдено {UUID2}", "events": [], "intent_detected": True},
    }
    runner = BenchmarkRunner({"naive": FakePipeline(responses)})
    runner.load(
        [
            BenchmarkCase(query="запрос 1", expected_event_ids=[UUID1]),
            BenchmarkCase(query="запрос 2", expected_event_ids=[UUID2]),
        ],
        name="b.json",
    )

    snapshot = runner.run_sync("naive")

    assert snapshot["status"] == "completed"
    assert snapshot["completed"] == 2
    assert snapshot["total"] == 2
    assert snapshot["metrics"]["total_predicted_ids"] == 2
    assert snapshot["metrics"]["total_relevant_ids"] == 2
    assert snapshot["metrics"]["micro_precision"] == 1.0
    assert snapshot["metrics"]["total_tokens"] == 240
    assert snapshot["metrics"]["avg_tokens_per_query"] == 120.0
    assert len(snapshot["results"]) == 2


def test_benchmark_runner_errors_and_state_guards():
    class ExplodingPipeline:
        def run(self, **kwargs):
            raise RuntimeError("boom")

    runner = BenchmarkRunner({"naive": ExplodingPipeline()})

    with pytest.raises(BenchmarkNotLoadedError):
        runner.run_sync("naive")

    runner.load([BenchmarkCase(query="q", expected_event_ids=[])])
    with pytest.raises(BenchmarkError):
        runner.run_sync("unknown")

    snapshot = runner.run_sync("naive")

    assert snapshot["status"] == "completed"
    row = snapshot["results"][0]
    assert row["error"] == "boom"
    assert row["predicted_event_ids"] == []
    assert snapshot["metrics"]["queries_with_errors"] == 1

    runner._run["status"] = "running"
    with pytest.raises(BenchmarkAlreadyRunningError):
        runner.load([BenchmarkCase(query="q2")])


def test_benchmark_template_has_expected_fields():
    assert len(BENCHMARK_TEMPLATE) >= 2
    for item in BENCHMARK_TEMPLATE:
        assert "query" in item
        assert "expected_event_ids" in item


def test_benchmark_results_to_csv_columns_and_join():
    csv_text = benchmark_results_to_csv(
        [
            {
                "index": 1,
                "query": "Порекомендуй эко, без уборки",
                "expected_event_ids": ["a", "b"],
                "excluded_event_ids": ["x"],
                "predicted_event_ids": ["b", "x", "c"],
                "relevant_event_ids": ["b"],
                "irrelevant_event_ids": ["x"],
                "unknown_event_ids": ["c"],
                "answer": "вот мероприятие, пожалуйста.",
                "error": None,
                "tokens": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "embedding_tokens": 5,
                    "total_tokens": 17,
                    "llm_calls": 2,
                    "embedding_calls": 1,
                },
            }
        ],
        rag_type="naive",
    )

    lines = csv_text.splitlines()
    assert lines[0].startswith("rag_type,index,query,")
    assert "excluded_event_ids" in lines[0]
    assert "unknown_event_ids" in lines[0]
    assert len(lines) == 2
    assert "naive" in lines[1]
    assert "Порекомендуй эко, без уборки" in lines[1]
    assert "a|b" in lines[1]
    assert "b|x|c" in lines[1]
    assert "b" in lines[1]


def test_benchmark_results_to_csv_handles_missing_tokens():
    csv_text = benchmark_results_to_csv(
        [{"index": 2, "query": "q", "expected_event_ids": [], "predicted_event_ids": [], "answer": "a"}],
        rag_type="modular",
    )
    assert "rag_type" in csv_text
    assert "modular,2" in csv_text
    assert ",,," in csv_text


def test_compute_metrics_judges_only_labelled_predictions_and_skips_errors():
    rows = [
        build_row(
            index=1,
            query="q",
            expected_event_ids=["a"],
            excluded_event_ids=["b"],
            response={"events": ["a", "b", "c", "d"], "text": "ok"},
            token_usage={"total_tokens": 100, "prompt_tokens": 70, "completion_tokens": 20,
                         "embedding_tokens": 10, "llm_calls": 2, "embedding_calls": 1},
        ),
        build_row(
            index=2,
            query="failed",
            expected_event_ids=["a"],
            excluded_event_ids=["b"],
            response={"events": [], "text": "ERROR"},
            token_usage={"total_tokens": 10, "llm_calls": 1},
            error="429",
        ),
    ]

    metrics = compute_metrics(rows)

    assert metrics["queries_total"] == 2
    assert metrics["queries_completed"] == 1
    assert metrics["queries_with_errors"] == 1
    assert metrics["total_predicted_ids"] == 4
    assert metrics["total_relevant_ids"] == 1
    assert metrics["total_irrelevant_ids"] == 1
    assert metrics["total_unknown_ids"] == 2
    assert metrics["micro_precision"] == 0.5
    assert metrics["micro_precision_all"] == 0.25
    assert metrics["unknown_prediction_rate"] == 0.5
    assert metrics["total_tokens"] == 110
    assert metrics["total_tokens_completed"] == 100
    assert metrics["failed_tokens"] == 10
    assert metrics["avg_tokens_per_query"] == 100.0


def test_benchmark_case_rejects_overlap_and_apply_feedback():
    with pytest.raises(ValidationError):
        BenchmarkCase(query="q", expected_event_ids=["a"], excluded_event_ids=["a"])

    case = BenchmarkCase(query="q", expected_event_ids=["a"], excluded_event_ids=["b"])

    liked = apply_case_feedback(case, "b", "like")
    assert liked.expected_event_ids == ["a", "b"]
    assert liked.excluded_event_ids == []

    disliked = apply_case_feedback(case, "a", "dislike")
    assert disliked.expected_event_ids == []
    assert disliked.excluded_event_ids == ["b", "a"]


def test_benchmark_tricky_100_file_is_valid():
    path = Path(__file__).resolve().parent.parent / "benchmark_tricky_100.json"
    assert path.exists(), "benchmark_tricky_100.json should be committed"

    cases, errors = parse_benchmark_cases(json.loads(path.read_text(encoding="utf-8")))
    assert not errors, errors[:3]
    assert len(cases) == 100, len(cases)
    queries = [case.query for case in cases]
    assert len(set(queries)) == 100, "duplicate queries"

    excluded_nonempty = sum(bool(case.excluded_event_ids) for case in cases)
    assert excluded_nonempty >= 50, "tricky benchmark should contain many exclusions"
    for case in cases:
        assert case.expected_event_ids, case.query
        if set(case.expected_event_ids) & set(case.excluded_event_ids):
            raise AssertionError(f"overlapping sets: {case.query}")


def test_benchmark_store_persists_multiple_and_active_selection(tmp_path):
    data_path = tmp_path / "benchmarks_data.json"
    state_path = tmp_path / "benchmark_state.json"
    store = BenchmarkStore(str(data_path), str(state_path))

    first = store.create_benchmark("Первый", [BenchmarkCase(query="q1")])
    second = store.create_benchmark("Второй", [BenchmarkCase(query="q2")])
    store.set_active(first.id)

    reloaded = BenchmarkStore(str(data_path), str(state_path))
    assert {item.name for item in reloaded.list_benchmarks()} == {"Первый", "Второй"}
    assert reloaded.get_active().id == first.id

    reloaded.set_active(second.id)
    assert BenchmarkStore(str(data_path), str(state_path)).get_active().id == second.id

    assert reloaded.delete_benchmark(second.id) is True
    assert reloaded.get_active() is None
    assert BenchmarkStore(str(data_path), str(state_path)).get_active() is None


def test_benchmark_runner_passes_profile_to_pipeline():
    seen_profiles = []

    class ProfilePipeline:
        def run(self, query, history=None, top_k=5, usage=None, profile=None):
            seen_profiles.append(profile)
            return {
                "response": {"text": "ok", "events": [], "intent_detected": True},
                "token_usage": usage.to_dict() if usage else None,
            }

    profile = {"interests": ["Экологическое"], "about": "Люблю природу"}
    runner = BenchmarkRunner({"naive": ProfilePipeline()}, profile_provider=lambda: profile)
    runner.load([BenchmarkCase(query="q")])

    runner.run_sync("naive")

    assert seen_profiles == [profile]
