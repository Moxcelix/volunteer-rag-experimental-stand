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
from typing import Sequence

from .classifier import GigaChatIntentClassifier
from .intent import CompositeUserIntent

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


def _handle_single(query: str, history: list[tuple[str, str]] | None, args) -> None:
    """Run single classification and print result."""
    classifier = GigaChatIntentClassifier(
        model_name=args.model,
        temperature=args.temperature,
    )

    result = classifier.classify(query, history)

    output = {
        "query": query,
        "history": [{"role": r, "content": c} for r, c in (history or [])],
        "model": result.model_name,
        "intent": result.intent.to_dict(),
        "raw_response": result.raw_response,
    }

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

    classifier = GigaChatIntentClassifier(
        model_name=args.model,
        temperature=args.temperature,
    )

    results = classifier.classify_batch(queries, histories)

    output = []
    for result, query in zip(results, queries):
        output.append({
            "query": query,
            "intent": result.intent.to_dict(),
            "model": result.model_name,
            "raw_response": result.raw_response,
        })

    print(json.dumps(output, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Intent Classifier for Volunteer RAG System",
    )
    parser.add_argument(
        "--model", "-m",
        default="GigaChat/GigaChat-4-708B-A41",
        help="GigaChat model name (default: GigaChat-3-Lightning)",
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
