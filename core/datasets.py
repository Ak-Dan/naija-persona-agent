# Purpose: Normalizes Amazon, Goodreads, and Yelp review files into shared index records.

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from core.retrieval import Document


FIELD_ALIASES = {
    "review_id": ["review_id", "reviewer_review_id", "id", "reviewID"],
    "user_id": ["user_id", "reviewerID", "reviewer_id", "user", "profile_id"],
    "item_id": ["item_id", "asin", "product_id", "book_id", "business_id", "gmap_id"],
    "title": ["title", "product_title", "book_title", "name", "business_name"],
    "category": ["category", "main_category", "categories", "genres", "cuisine_type"],
    "rating": ["rating", "overall", "stars", "score"],
    "timestamp": ["timestamp", "unixReviewTime", "review_date", "date", "time"],
    "text": ["review_text", "reviewText", "text", "body", "content"],
    "summary": ["summary", "headline", "review_summary"],
    "verified_purchase": ["verified_purchase", "verified", "verifiedPurchase"],
}


@dataclass(frozen=True)
class IndexedReview:
    """A normalized review chunk ready for retrieval and evaluation."""

    review_id: str
    corpus: str
    user_id: str
    item_id: str
    title: str
    category: str
    rating: float | None
    timestamp: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class IndexedItem:
    """An item-level document aggregated from one or more reviews."""

    item_id: str
    title: str
    category: str
    corpus: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class Interaction:
    """A user-item interaction used for temporal recommendation evaluation."""

    review_id: str
    user_id: str
    item_id: str
    rating: float | None
    timestamp: str
    corpus: str
    category: str
    title: str
    text: str


def load_records(path: Path) -> Iterable[dict[str, Any]]:
    """Read CSV, JSONL, or JSON array files as dictionaries."""

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            yield from csv.DictReader(file)
        return

    if suffix in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                stripped = line.strip()
                if stripped:
                    yield json.loads(stripped)
        return

    if suffix == ".json":
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, list):
            for row in data:
                if isinstance(row, dict):
                    yield row
            return
        if isinstance(data, dict):
            rows = data.get("reviews") or data.get("data") or data.get("rows")
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        yield row
                return

    raise ValueError(f"Unsupported input format for {path}. Use CSV, JSONL, NDJSON, or JSON array.")


def normalize_review(record: dict[str, Any], *, corpus: str, row_number: int) -> IndexedReview:
    """Convert a raw corpus row into the shared review schema."""

    user_id = str(_first(record, FIELD_ALIASES["user_id"], default=f"unknown-user-{row_number}"))
    item_id = str(_first(record, FIELD_ALIASES["item_id"], default=f"{corpus}-item-{row_number}"))
    review_id = str(_first(record, FIELD_ALIASES["review_id"], default=f"{corpus}-{user_id}-{item_id}-{row_number}"))
    title = str(_first(record, FIELD_ALIASES["title"], default=item_id))
    category_value = _first(record, FIELD_ALIASES["category"], default=corpus)
    category = _normalize_category(category_value, corpus)
    rating = _parse_rating(_first(record, FIELD_ALIASES["rating"], default=None))
    timestamp = _normalize_timestamp(_first(record, FIELD_ALIASES["timestamp"], default=None), row_number)
    text = _normalize_text(
        _first(record, FIELD_ALIASES["text"], default=""),
        _first(record, FIELD_ALIASES["summary"], default=""),
    )

    metadata = dict(record)
    metadata.update(
        {
            "source_corpus": corpus,
            "normalized_category": category,
            "verified_purchase": _first(record, FIELD_ALIASES["verified_purchase"], default=None),
        }
    )

    return IndexedReview(
        review_id=review_id,
        corpus=corpus,
        user_id=user_id,
        item_id=item_id,
        title=title,
        category=category,
        rating=rating,
        timestamp=timestamp,
        text=text,
        metadata=_json_safe(metadata),
    )


def aggregate_items(reviews: Iterable[IndexedReview], *, max_reviews_per_item: int = 8) -> list[IndexedItem]:
    """Aggregate review chunks into item-level documents for recommendation ranking."""

    grouped: dict[str, list[IndexedReview]] = {}
    for review in reviews:
        grouped.setdefault(review.item_id, []).append(review)

    items: list[IndexedItem] = []
    for item_id, item_reviews in grouped.items():
        sorted_reviews = sorted(item_reviews, key=lambda review: review.timestamp)
        first = sorted_reviews[-1]
        review_snippets = [review.text for review in sorted_reviews[-max_reviews_per_item:] if review.text]
        ratings = [review.rating for review in sorted_reviews if review.rating is not None]
        avg_rating = sum(ratings) / len(ratings) if ratings else None
        items.append(
            IndexedItem(
                item_id=item_id,
                title=first.title,
                category=first.category,
                corpus=first.corpus,
                text=" ".join(review_snippets)[:5000],
                metadata={
                    "review_count": len(sorted_reviews),
                    "avg_rating": avg_rating,
                    "latest_timestamp": first.timestamp,
                    "source_corpus": first.corpus,
                },
            )
        )
    return sorted(items, key=lambda item: item.item_id)


def review_to_interaction(review: IndexedReview) -> Interaction:
    """Convert a normalized review into the interaction format used by evaluators."""

    return Interaction(
        review_id=review.review_id,
        user_id=review.user_id,
        item_id=review.item_id,
        rating=review.rating,
        timestamp=review.timestamp,
        corpus=review.corpus,
        category=review.category,
        title=review.title,
        text=review.text,
    )


def item_to_document(item: IndexedItem) -> Document:
    """Convert an indexed item into the ranking document used by hybrid retrieval."""

    return Document(
        item_id=item.item_id,
        title=item.title,
        text=item.text,
        category=item.category,
        metadata={**item.metadata, "corpus": item.corpus},
    )


def write_jsonl(path: Path, rows: Iterable[Any]) -> int:
    """Write dataclass or dictionary rows to JSONL and return the row count."""

    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            payload = asdict(row) if hasattr(row, "__dataclass_fields__") else row
            file.write(json.dumps(_json_safe(payload), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into dictionaries, returning an empty list when missing."""

    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def load_indexed_reviews(index_dir: Path) -> list[IndexedReview]:
    """Load normalized reviews from an index directory."""

    return [
        IndexedReview(**row)
        for row in read_jsonl(index_dir / "reviews.jsonl")
    ]


def load_indexed_items(index_dir: Path) -> list[IndexedItem]:
    """Load item documents from an index directory."""

    return [
        IndexedItem(**row)
        for row in read_jsonl(index_dir / "items.jsonl")
    ]


def load_documents(index_dir: Path) -> list[Document]:
    """Load rankable documents from an index directory."""

    return [item_to_document(item) for item in load_indexed_items(index_dir)]


def load_interactions(index_dir: Path) -> list[Interaction]:
    """Load user-item interactions from an index directory."""

    return [
        Interaction(**row)
        for row in read_jsonl(index_dir / "interactions.jsonl")
    ]


def _first(record: dict[str, Any], aliases: list[str], *, default: Any) -> Any:
    for alias in aliases:
        if alias in record and record[alias] not in (None, ""):
            return record[alias]
    return default


def _normalize_text(text: Any, summary: Any) -> str:
    parts = [str(part).strip() for part in (summary, text) if str(part).strip()]
    return " ".join(parts)


def _normalize_category(value: Any, corpus: str) -> str:
    if isinstance(value, list):
        if value:
            return str(value[0]).lower().replace(" ", "-")
        return corpus
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped.replace("'", '"'))
                if isinstance(parsed, list) and parsed:
                    return str(parsed[0]).lower().replace(" ", "-")
            except json.JSONDecodeError:
                pass
        if "," in stripped:
            stripped = stripped.split(",", maxsplit=1)[0]
        return stripped.lower().replace(" ", "-") or corpus
    return corpus


def _parse_rating(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        rating = float(value)
    except (TypeError, ValueError):
        return None
    if rating < 0:
        return None
    return max(1.0, min(5.0, rating))


def _normalize_timestamp(value: Any, row_number: int) -> str:
    if value in (None, ""):
        return f"1970-01-01T00:00:{row_number % 60:02d}+00:00"
    if isinstance(value, (int, float)):
        numeric = float(value)
        if numeric > 10_000_000_000:
            numeric = numeric / 1000.0
        return datetime.fromtimestamp(numeric, tz=timezone.utc).isoformat()
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.isoformat()
    except ValueError:
        return f"1970-01-01T00:00:{row_number % 60:02d}+00:00"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(row_value) for key, row_value in value.items()}
    if isinstance(value, list):
        return [_json_safe(row_value) for row_value in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
