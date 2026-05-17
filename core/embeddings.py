# Purpose: Provides embedding generation with a deterministic fallback for offline judging.

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

from core.config import Settings, get_settings


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_'-]+")


def _tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


@dataclass(frozen=True)
class EmbeddingResult:
    """A single embedding vector plus metadata about how it was produced."""

    vector: list[float]
    model: str
    deterministic_fallback: bool


class EmbeddingClient:
    """Embedding adapter.

    The production architecture expects BAAI/bge-large-en-v1.5. This skeleton avoids model
    downloads by default and uses a stable hashing embedder so retrieval code remains runnable.
    Replace this class internals with sentence-transformers when the indexed corpus is available.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.dimension = self.settings.embedding_dimension
        self.model_name = self.settings.embedding_model

    def embed_text(self, text: str) -> EmbeddingResult:
        """Embed text into a normalized vector using deterministic token hashing."""

        vector = [0.0] * self.dimension
        for token in _tokens(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
            for offset in range(0, 16, 4):
                bucket = int.from_bytes(digest[offset : offset + 2], "big") % self.dimension
                sign = 1.0 if digest[offset + 2] % 2 == 0 else -1.0
                magnitude = 1.0 + (digest[offset + 3] / 255.0)
                vector[bucket] += sign * magnitude

        norm = math.sqrt(sum(value * value for value in vector))
        if norm > 0:
            vector = [value / norm for value in vector]

        return EmbeddingResult(
            vector=vector,
            model=self.model_name,
            deterministic_fallback=True,
        )

    def embed_many(self, texts: list[str]) -> list[EmbeddingResult]:
        """Embed a batch of texts with the same deterministic behavior as embed_text."""

        return [self.embed_text(text) for text in texts]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity for normalized or unnormalized dense vectors."""

    if not left or not right or len(left) != len(right):
        return 0.0

    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
