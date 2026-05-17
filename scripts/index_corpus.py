# Purpose: Ingests raw review corpora into normalized local indexes for retrieval and evaluation.

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from core.datasets import (  # noqa: E402
    IndexedReview,
    aggregate_items,
    load_records,
    normalize_review,
    review_to_interaction,
    write_jsonl,
)
from tasks.task_b.data import OFFLINE_RECOMMENDATION_CATALOG  # noqa: E402


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    reviews = build_demo_reviews() if args.demo else load_source_reviews(args)

    if args.limit is not None:
        reviews = reviews[: args.limit]
    if not reviews:
        raise SystemExit(
            "No reviews were indexed. Pass --amazon/--goodreads/--yelp, --source corpus:path, or --demo."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    items = aggregate_items(reviews)
    interactions = [review_to_interaction(review) for review in reviews]

    review_count = write_jsonl(output_dir / "reviews.jsonl", reviews)
    item_count = write_jsonl(output_dir / "items.jsonl", items)
    interaction_count = write_jsonl(output_dir / "interactions.jsonl", interactions)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "review_count": review_count,
        "item_count": item_count,
        "interaction_count": interaction_count,
        "sources": args.source or [],
        "demo": args.demo,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Normalize raw review corpora into data/indexed.")
    parser.add_argument("--amazon", type=Path, help="Path to Amazon Reviews CSV/JSON/JSONL.")
    parser.add_argument("--goodreads", type=Path, help="Path to Goodreads CSV/JSON/JSONL.")
    parser.add_argument("--yelp", type=Path, help="Path to Yelp CSV/JSON/JSONL.")
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="Additional source as corpus:path, for example amazon:data/raw/amazon.jsonl.",
    )
    parser.add_argument("--output-dir", default="data/indexed", help="Directory for normalized index files.")
    parser.add_argument("--limit", type=int, help="Optional maximum number of reviews to ingest.")
    parser.add_argument("--demo", action="store_true", help="Build a tiny synthetic index for smoke tests.")
    return parser.parse_args()


def load_source_reviews(args: argparse.Namespace) -> list[IndexedReview]:
    """Load all requested source files into normalized review records."""

    sources: list[tuple[str, Path]] = []
    if args.amazon:
        sources.append(("amazon", args.amazon))
    if args.goodreads:
        sources.append(("goodreads", args.goodreads))
    if args.yelp:
        sources.append(("yelp", args.yelp))

    for source in args.source:
        if ":" not in source:
            raise SystemExit(f"Invalid --source value {source!r}. Expected corpus:path.")
        corpus, path = source.split(":", maxsplit=1)
        sources.append((corpus.strip().lower(), Path(path)))

    reviews: list[IndexedReview] = []
    seen_review_ids: set[str] = set()
    for corpus, path in sources:
        if not path.exists():
            raise SystemExit(f"Input file not found: {path}")
        for row_number, record in enumerate(load_records(path), start=1):
            review = normalize_review(record, corpus=corpus, row_number=row_number)
            if review.review_id in seen_review_ids:
                continue
            seen_review_ids.add(review.review_id)
            reviews.append(review)

    return reviews


def build_demo_reviews() -> list[IndexedReview]:
    """Create deterministic sample reviews so the full pipeline is runnable without private data."""

    reviews: list[IndexedReview] = []
    base_time = datetime(2025, 1, 1, tzinfo=timezone.utc)
    users = [
        ("demo-user-jos", "Jos", [5, 4, 4, 5, 3, 4]),
        ("demo-user-lagos", "Lagos-Mainland", [4, 5, 3, 4, 4, 5]),
        ("demo-user-kano", "Kano", [3, 4, 4, 2, 5, 4]),
    ]
    for user_index, (user_id, region, ratings) in enumerate(users):
        for item_index, document in enumerate(OFFLINE_RECOMMENDATION_CATALOG[:12]):
            rating = ratings[item_index % len(ratings)]
            timestamp = base_time + timedelta(days=(user_index * 20) + item_index)
            reviews.append(
                IndexedReview(
                    review_id=f"demo-{user_id}-{document.item_id}",
                    corpus=str(document.metadata.get("corpus", "demo")),
                    user_id=user_id,
                    item_id=document.item_id,
                    title=document.title,
                    category=document.category,
                    rating=float(rating),
                    timestamp=timestamp.isoformat(),
                    text=(
                        f"{region} user review for {document.title}. {document.text} "
                        f"Rating reflects local context, price, power, logistics, and repairability."
                    ),
                    metadata={**document.metadata, "region_tag": region, "demo": True},
                )
            )
    return reviews


if __name__ == "__main__":
    main()
