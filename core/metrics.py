# Purpose: Implements offline metrics for review simulation and recommendation ranking.

from __future__ import annotations

import math
from statistics import mean

from core.embeddings import EmbeddingClient, cosine_similarity
from core.retrieval import tokenize


def rmse(predicted: list[float], actual: list[float]) -> float:
    """Compute root mean squared error for aligned rating lists."""

    if not predicted or len(predicted) != len(actual):
        raise ValueError("RMSE requires non-empty aligned prediction and reference lists.")
    return math.sqrt(mean((pred - ref) ** 2 for pred, ref in zip(predicted, actual, strict=True)))


def rouge_l_f1(candidate: str, reference: str) -> float:
    """Compute ROUGE-L F1 using longest common subsequence over word tokens."""

    candidate_tokens = tokenize(candidate)
    reference_tokens = tokenize(reference)
    if not candidate_tokens or not reference_tokens:
        return 0.0
    lcs = _lcs_length(candidate_tokens, reference_tokens)
    precision = lcs / len(candidate_tokens)
    recall = lcs / len(reference_tokens)
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def semantic_similarity(candidate: str, reference: str, embedder: EmbeddingClient | None = None) -> float:
    """Approximate BERTScore-style semantic similarity with the configured embedder fallback."""

    resolved_embedder = embedder or EmbeddingClient()
    candidate_vector = resolved_embedder.embed_text(candidate).vector
    reference_vector = resolved_embedder.embed_text(reference).vector
    return max(0.0, cosine_similarity(candidate_vector, reference_vector))


def dcg_at_k(relevance: list[float], *, k: int = 10) -> float:
    """Compute discounted cumulative gain at K."""

    return sum(rel / math.log2(index + 2) for index, rel in enumerate(relevance[:k]))


def ndcg_at_k(relevance: list[float], *, k: int = 10) -> float:
    """Compute normalized discounted cumulative gain at K."""

    dcg = dcg_at_k(relevance, k=k)
    ideal = dcg_at_k(sorted(relevance, reverse=True), k=k)
    if ideal == 0:
        return 0.0
    return dcg / ideal


def hit_rate_at_k(relevance: list[float], *, k: int = 10) -> float:
    """Return 1 when any relevant item appears in the top K, else 0."""

    return 1.0 if any(score > 0 for score in relevance[:k]) else 0.0


def safe_mean(values: list[float]) -> float:
    """Return the mean of values, or zero for empty lists."""

    return mean(values) if values else 0.0


def _lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for column, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[column - 1] + 1)
            else:
                current.append(max(previous[column], current[-1]))
        previous = current
    return previous[-1]
