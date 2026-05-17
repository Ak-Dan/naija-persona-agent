# Purpose: Provides filesystem-backed access to indexed documents for API and scripts.

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from core.config import get_settings
from core.datasets import load_documents, load_indexed_reviews
from core.retrieval import Document
from core.vector_store import SearchResult
from core.retrieval import hybrid_rank


@lru_cache(maxsize=8)
def load_catalog(index_dir: str | None = None) -> tuple[Document, ...]:
    """Load rankable item documents from disk, caching them for API calls."""

    resolved_dir = Path(index_dir or get_settings().index_dir)
    documents = load_documents(resolved_dir)
    return tuple(documents)


def search_indexed_reviews(collection_name: str, query: str, *, top_k: int) -> list[SearchResult]:
    """Search normalized review chunks from disk when ChromaDB is not available."""

    _ = collection_name
    index_dir = Path(get_settings().index_dir)
    reviews = load_indexed_reviews(index_dir)
    if not reviews:
        return []

    documents = [
        Document(
            item_id=review.review_id,
            title=review.title,
            text=review.text,
            category=review.category,
            metadata={
                **review.metadata,
                "user_id": review.user_id,
                "source_item_id": review.item_id,
                "rating": review.rating,
                "timestamp": review.timestamp,
                "corpus": review.corpus,
            },
        )
        for review in reviews
    ]

    ranked = hybrid_rank(query, documents, top_k=top_k)
    return [
        SearchResult(
            item_id=result.document.item_id,
            text=result.document.text,
            score=result.score,
            metadata=result.document.metadata,
        )
        for result in ranked
    ]
