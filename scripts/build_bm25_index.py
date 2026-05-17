# Purpose: Builds a serialized sparse-token index from normalized local documents.

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from core.datasets import load_documents  # noqa: E402
from core.retrieval import tokenize  # noqa: E402


def main() -> None:
    args = parse_args()
    index_dir = Path(args.index_dir)
    documents = load_documents(index_dir)
    if not documents:
        raise SystemExit("No item documents found. Run scripts/index_corpus.py first.")

    tokenized_docs = [tokenize(f"{doc.title} {doc.text} {doc.category}") for doc in documents]
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized_docs:
        document_frequency.update(set(tokens))

    doc_count = len(documents)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "document_count": doc_count,
        "algorithm": "bm25-compatible-token-index",
        "documents": [
            {
                "item_id": document.item_id,
                "title": document.title,
                "category": document.category,
                "tokens": tokens,
                "length": len(tokens),
            }
            for document, tokens in zip(documents, tokenized_docs, strict=True)
        ],
        "idf": {
            token: math.log((doc_count - df + 0.5) / (df + 0.5) + 1.0)
            for token, df in sorted(document_frequency.items())
        },
    }

    output_path = Path(args.output_path) if args.output_path else index_dir / "bm25_index.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output_path": str(output_path), "document_count": doc_count}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a sparse BM25 token index.")
    parser.add_argument("--index-dir", default="data/indexed", help="Directory created by index_corpus.py.")
    parser.add_argument("--output-path", help="Optional path for the sparse index JSON.")
    return parser.parse_args()


if __name__ == "__main__":
    main()
