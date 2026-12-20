"""
CLI entry-point for the intent classifier module.

Usage:
    python -m intent_classifier "найдёшь мне мероприятия в Москве?"
    python -m intent_classifier --history "system:hello" "user:hi" "find events"
    python -m intent_classifier --batch tests/data/batch_queries.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from shared.llm_client import DEFAULT_CHAT_MODEL

from .classifier import GigaChatIntentClassifier
from .intent import IntentClassificationResult

logger = logging.getLogger(__name__)


def _parse_history(raw: list[str]) -> list[tuple[str, str]]:
    """Parse --history items in 'role:message' format."""
    result = []
    for item in raw:
        if ":" not in item:
            logger.warning("Skipping malformed history item: %s", item)
            continue
        role, _, content = item.partition(":")
        result.append((role.strip().lower(), content.strip()))
    return result


def _make_classifier(args) -> GigaChatIntentClassifier:
    """Build a classifier configured from CLI arguments."""
    return GigaChatIntentClassifier(
        model_name=args.model,
        temperature=args.temperature,
    )


def _result_payload(
    query: str,
    result: IntentClassificationResult,
    history: list[tuple[str, str]] | None = None,
) -> dict:
    """Format a classification result for JSON output."""
    payload: dict = {"query": query}
    if history is not None:
        payload["history"] = [
            {"role": role, "content": content} for role, content in history
        ]
    payload["model"] = result.model_name
    payload["intent"] = result.intent.to_dict()
    payload["raw_response"] = result.raw_response
    return payload


def _handle_single(query: str, history: list[tuple[str, str]] | None, args) -> None:
    """Run single classification and print result."""
    result = _make_classifier(args).classify(query, history)
    output = _result_payload(query, result, history or [])
    print(json.dumps(output, ensure_ascii=False, indent=2))


def _handle_batch(batch_path: str, args) -> None:
    """Run batch classification from a JSON file."""
    batch_file = Path(batch_path)
    if not batch_file.exists():
        logger.error("Batch file not found: %s", batch_path)
        sys.exit(1)

    data = json.loads(batch_file.read_text(encoding="utf-8"))

    queries = data.get("queries", [])
    histories = data.get("histories", [None] * len(queries))

    results = _make_classifier(args).classify_batch(queries, histories)

    output = [
        _result_payload(query, result)
        for result, query in zip(results, queries)
    ]
    print(json.dumps(output, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Intent Classifier for Volunteer RAG System",
    )
    parser.add_argument(
        "--model", "-m",
        default=DEFAULT_CHAT_MODEL,
        help=f"GigaChat model name (default: {DEFAULT_CHAT_MODEL})",
    )
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=0.0,
        help="Generation temperature (default: 0.0 for reproducibility)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )

    subparsers = parser.add_subparsers(dest="command")

    # Single query
    single = subparsers.add_parser("single", help="Classify a single query")
    single.add_argument("query", help="User query to classify")
    single.add_argument(
        "--history", "-H",
        nargs="*",
        default=[],
        help="Dialogue history in 'role:message' format",
    )

    # Batch
    batch = subparsers.add_parser("batch", help="Batch classify from JSON file")
    batch.add_argument("batch_file", help="Path to JSON file with queries")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.command == "single":
        history = _parse_history(args.history) if args.history else None
        _handle_single(args.query, history, args)
    elif args.command == "batch":
        _handle_batch(args.batch_file, args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
