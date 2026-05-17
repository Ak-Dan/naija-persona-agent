# Purpose: Evaluates review simulation with RMSE, ROUGE-L, and semantic similarity.

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from core.datasets import IndexedReview, load_indexed_reviews  # noqa: E402
from core.metrics import rmse, rouge_l_f1, safe_mean, semantic_similarity  # noqa: E402
from tasks.task_a.graph import run_review_simulation  # noqa: E402


def main() -> None:
    args = parse_args()
    reviews = load_indexed_reviews(Path(args.index_dir))
    if not reviews:
        raise SystemExit("No indexed reviews found. Run scripts/index_corpus.py first.")

    grouped = group_reviews(reviews)
    predictions: list[float] = []
    references: list[float] = []
    rouge_scores: list[float] = []
    semantic_scores: list[float] = []
    examples: list[dict[str, object]] = []

    for user_id, user_reviews in grouped.items():
        sorted_reviews = sorted(user_reviews, key=lambda row: row.timestamp)
        for index, target in enumerate(sorted_reviews):
            if args.max_examples is not None and len(examples) >= args.max_examples:
                break
            if target.rating is None or not target.text:
                continue
            history = sorted_reviews[:index]
            if not history:
                continue

            persona = build_persona(user_id, history)
            product_details = {
                "name": target.title,
                "category": target.category,
                "price_tier": str(target.metadata.get("price_tier", "unknown")),
                "key_features": infer_key_features(target),
            }
            result = run_review_simulation(user_persona=persona, product_details=product_details)
            predicted_rating = float(result["star_rating"])

            predictions.append(predicted_rating)
            references.append(float(target.rating))
            rouge = rouge_l_f1(result["review_text"], target.text)
            semantic = semantic_similarity(result["review_text"], target.text)
            rouge_scores.append(rouge)
            semantic_scores.append(semantic)
            examples.append(
                {
                    "user_id": user_id,
                    "review_id": target.review_id,
                    "item_id": target.item_id,
                    "actual_rating": target.rating,
                    "predicted_rating": predicted_rating,
                    "rouge_l_f1": rouge,
                    "semantic_similarity": semantic,
                    "generated_review": result["review_text"],
                    "reference_review": target.text,
                }
            )
        if args.max_examples is not None and len(examples) >= args.max_examples:
            break

    if not examples:
        raise SystemExit("No evaluable Task A examples found. Need users with at least 2 rated reviews.")

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "example_count": len(examples),
        "rmse": rmse(predictions, references),
        "rouge_l_f1": safe_mean(rouge_scores),
        "semantic_similarity": safe_mean(semantic_scores),
        "semantic_similarity_note": (
            "Uses deterministic embedding cosine as a BERTScore-style offline proxy. "
            "Install bert-score and swap this metric when model downloads are allowed."
        ),
        "examples": examples,
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "example_count": report["example_count"],
                "rmse": report["rmse"],
                "rouge_l_f1": report["rouge_l_f1"],
                "semantic_similarity": report["semantic_similarity"],
            },
            indent=2,
        )
    )
    print(f"Wrote {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Task A review simulation.")
    parser.add_argument("--index-dir", default="data/indexed", help="Directory created by index_corpus.py.")
    parser.add_argument("--output-path", default="reports/task_a_eval.json")
    parser.add_argument("--max-examples", type=int)
    return parser.parse_args()


def group_reviews(reviews: list[IndexedReview]) -> dict[str, list[IndexedReview]]:
    grouped: dict[str, list[IndexedReview]] = defaultdict(list)
    for review in reviews:
        grouped[review.user_id].append(review)
    return grouped


def build_persona(user_id: str, history: list[IndexedReview]) -> str:
    ratings = [review.rating for review in history if review.rating is not None]
    avg_rating = sum(ratings) / len(ratings) if ratings else 3.0
    categories = sorted({review.category for review in history})
    region = next(
        (
            str(review.metadata.get("region_tag"))
            for review in reversed(history)
            if review.metadata.get("region_tag")
        ),
        "Other",
    )
    style = "terse analytical skeptical" if avg_rating < 3.3 else "balanced specific"
    return (
        f"user_id: {user_id}; review_count: {len(history)}; avg_rating: {avg_rating:.2f}; "
        f"categories: {', '.join(categories)}; style_markers: {style}; region {region}"
    )


def infer_key_features(review: IndexedReview) -> list[str]:
    metadata_features = review.metadata.get("key_features")
    if isinstance(metadata_features, list):
        return [str(feature) for feature in metadata_features]
    category = review.category.lower()
    if "phone" in category:
        return ["battery endurance", "camera quality", "repairability"]
    if "restaurant" in category or "food" in category:
        return ["flavor", "packaging", "delivery reliability"]
    if "book" in category:
        return ["prose", "themes", "reader fit"]
    return ["price-to-quality ratio", "build quality", "real-world performance"]


if __name__ == "__main__":
    main()
