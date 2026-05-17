# Purpose: Evaluates recommendation ranking with temporal holdout NDCG@10 and Hit Rate@10.

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from core.datasets import Interaction, load_documents, load_interactions  # noqa: E402
from core.metrics import dcg_at_k, hit_rate_at_k, safe_mean  # noqa: E402
from core.retrieval import Document, category_cap, hybrid_rank  # noqa: E402


def main() -> None:
    args = parse_args()
    index_dir = Path(args.index_dir)
    documents = load_documents(index_dir)
    interactions = load_interactions(index_dir)
    if not documents or not interactions:
        raise SystemExit("No indexed documents/interactions found. Run scripts/index_corpus.py first.")

    docs_by_id = {document.item_id: document for document in documents}
    grouped = group_interactions(interactions)
    per_user: list[dict[str, object]] = []

    for user_id, user_interactions in grouped.items():
        if args.max_users is not None and len(per_user) >= args.max_users:
            break
        sorted_interactions = sorted(user_interactions, key=lambda row: row.timestamp)
        if len(sorted_interactions) < 3:
            continue

        split_index = max(1, int(len(sorted_interactions) * (1.0 - args.holdout_fraction)))
        train = sorted_interactions[:split_index]
        holdout = sorted_interactions[split_index:]
        relevant_ids = {
            row.item_id
            for row in holdout
            if row.rating is not None and row.rating >= args.relevance_threshold
        }
        if not relevant_ids:
            continue

        seen_ids = {row.item_id for row in train}
        candidates = [document for document in documents if document.item_id not in seen_ids]
        if not candidates:
            continue

        query = build_user_query(user_id, train, docs_by_id)
        ranked = category_cap(hybrid_rank(query, candidates, top_k=max(args.k * 3, args.k)), top_k=args.k)
        predicted_ids = [row.document.item_id for row in ranked]
        relevance = [1.0 if item_id in relevant_ids else 0.0 for item_id in predicted_ids]
        relevance.extend([0.0] * (args.k - len(relevance)))
        ideal = [1.0] * min(args.k, len(relevant_ids)) + [0.0] * max(0, args.k - len(relevant_ids))
        ideal_dcg = dcg_at_k(ideal, k=args.k)
        ndcg = dcg_at_k(relevance, k=args.k) / ideal_dcg if ideal_dcg else 0.0

        per_user.append(
            {
                "user_id": user_id,
                "train_count": len(train),
                "holdout_count": len(holdout),
                "relevant_holdout_count": len(relevant_ids),
                "recommended_item_ids": predicted_ids,
                "ndcg_at_k": ndcg,
                "hit_rate_at_k": hit_rate_at_k(relevance, k=args.k),
            }
        )

    if not per_user:
        raise SystemExit("No users had enough temporal interactions and relevant holdout items.")

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metric": {"k": args.k, "relevance_threshold": args.relevance_threshold},
        "user_count": len(per_user),
        "ndcg_at_k": safe_mean([float(row["ndcg_at_k"]) for row in per_user]),
        "hit_rate_at_k": safe_mean([float(row["hit_rate_at_k"]) for row in per_user]),
        "per_user": per_user,
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("user_count", "ndcg_at_k", "hit_rate_at_k")}, indent=2))
    print(f"Wrote {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Task B recommendation ranking.")
    parser.add_argument("--index-dir", default="data/indexed", help="Directory created by index_corpus.py.")
    parser.add_argument("--output-path", default="reports/task_b_eval.json")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--relevance-threshold", type=float, default=4.0)
    parser.add_argument("--max-users", type=int)
    return parser.parse_args()


def group_interactions(interactions: list[Interaction]) -> dict[str, list[Interaction]]:
    grouped: dict[str, list[Interaction]] = defaultdict(list)
    for interaction in interactions:
        grouped[interaction.user_id].append(interaction)
    return grouped


def build_user_query(
    user_id: str,
    train: list[Interaction],
    docs_by_id: dict[str, Document],
) -> str:
    """Build a retrieval query from observed history without peeking at the holdout."""

    liked = [row for row in train if row.rating is None or row.rating >= 4.0]
    source_rows = liked[-5:] if liked else train[-5:]
    fragments = [user_id]
    for row in source_rows:
        fragments.extend([row.title, row.category, row.text[:500]])
        if row.item_id in docs_by_id:
            fragments.append(docs_by_id[row.item_id].text[:500])
    return " ".join(fragments)


if __name__ == "__main__":
    main()
