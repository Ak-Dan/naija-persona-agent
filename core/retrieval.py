# Purpose: Implements lightweight hybrid retrieval helpers for Task B ranking.

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

from core.embeddings import EmbeddingClient, cosine_similarity


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_'-]+")


@dataclass(frozen=True)
class Document:
    """A rankable recommendation or review document."""

    item_id: str
    title: str
    text: str
    category: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RankedDocument:
    """A document with a fused retrieval score."""

    document: Document
    score: float


def tokenize(text: str) -> list[str]:
    """Tokenize text with a deliberately simple analyzer suitable for BM25 smoke tests."""

    return TOKEN_PATTERN.findall(text.lower())


def reciprocal_rank_fusion(rankings: list[list[str]], *, k: int = 60) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists without relying on incompatible score scales."""

    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            fused[item_id] = fused.get(item_id, 0.0) + (1.0 / (k + rank))
    return sorted(fused.items(), key=lambda row: row[1], reverse=True)


def dense_rank(query: str, documents: list[Document], embedder: EmbeddingClient) -> list[str]:
    """Rank documents by deterministic dense similarity."""

    query_vector = embedder.embed_text(query).vector
    scored: list[tuple[str, float]] = []
    for document in documents:
        doc_text = f"{document.title} {document.text} {document.category}"
        doc_vector = embedder.embed_text(doc_text).vector
        scored.append((document.item_id, cosine_similarity(query_vector, doc_vector)))
    return [item_id for item_id, _ in sorted(scored, key=lambda row: row[1], reverse=True)]


def sparse_rank(query: str, documents: list[Document]) -> list[str]:
    """Rank documents by BM25 when available, with a small TF-IDF fallback."""

    tokenized_docs = [tokenize(f"{doc.title} {doc.text}") for doc in documents]
    query_tokens = tokenize(query)
    if not documents:
        return []

    try:
        from rank_bm25 import BM25Okapi

        bm25 = BM25Okapi(tokenized_docs)
        scores = bm25.get_scores(query_tokens)
        scored = [(doc.item_id, float(score)) for doc, score in zip(documents, scores, strict=True)]
    except Exception:
        scored = _fallback_sparse_scores(query_tokens, documents, tokenized_docs)

    return [item_id for item_id, _ in sorted(scored, key=lambda row: row[1], reverse=True)]


def hybrid_rank(
    query: str,
    documents: list[Document],
    *,
    embedder: EmbeddingClient | None = None,
    top_k: int = 10,
) -> list[RankedDocument]:
    """Run dense plus sparse retrieval and combine them with reciprocal rank fusion."""

    if not documents:
        return []

    resolved_embedder = embedder or EmbeddingClient()
    dense_ids = dense_rank(query, documents, resolved_embedder)
    sparse_ids = sparse_rank(query, documents)
    fused = reciprocal_rank_fusion([dense_ids, sparse_ids])

    by_id = {document.item_id: document for document in documents}
    ranked = [
        RankedDocument(document=by_id[item_id], score=score)
        for item_id, score in fused
        if item_id in by_id
    ]
    return ranked[:top_k]


def category_cap(
    ranked_documents: Iterable[RankedDocument],
    *,
    max_per_category: int = 3,
    top_k: int = 10,
) -> list[RankedDocument]:
    """Apply a lightweight diversity post-filter after relevance ranking."""

    selected: list[RankedDocument] = []
    category_counts: dict[str, int] = {}
    overflow: list[RankedDocument] = []

    for ranked in ranked_documents:
        category = ranked.document.category
        if category_counts.get(category, 0) < max_per_category:
            selected.append(ranked)
            category_counts[category] = category_counts.get(category, 0) + 1
        else:
            overflow.append(ranked)

        if len(selected) == top_k:
            break

    if len(selected) < top_k:
        selected.extend(overflow[: top_k - len(selected)])

    return selected[:top_k]


def _fallback_sparse_scores(
    query_tokens: list[str],
    documents: list[Document],
    tokenized_docs: list[list[str]],
) -> list[tuple[str, float]]:
    """Compute a tiny TF-IDF score if rank_bm25 is unavailable."""

    doc_count = max(len(documents), 1)
    document_frequency: dict[str, int] = {}
    for doc_tokens in tokenized_docs:
        for token in set(doc_tokens):
            document_frequency[token] = document_frequency.get(token, 0) + 1

    scores: list[tuple[str, float]] = []
    for document, doc_tokens in zip(documents, tokenized_docs, strict=True):
        score = 0.0
        length_norm = max(len(doc_tokens), 1)
        for token in query_tokens:
            term_frequency = doc_tokens.count(token) / length_norm
            idf = math.log((doc_count + 1) / (document_frequency.get(token, 0) + 1)) + 1.0
            score += term_frequency * idf
        scores.append((document.item_id, score))
    return scores
