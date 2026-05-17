# Purpose: Defines the typed state carried through the Task A review simulation graph.

from __future__ import annotations

from typing import Any, TypedDict


class TaskAState(TypedDict, total=False):
    """State schema for review simulation and rating calibration."""

    user_persona: str
    product_details: dict[str, Any]
    parsed_persona: dict[str, Any]
    user_history: list[dict[str, Any]]
    item_metadata: dict[str, Any]
    item_context: dict[str, Any]
    tone_flags: dict[str, Any]
    rating_distribution: dict[int, float]
    rating_range: tuple[float, float]
    star_rating: int
    review_text: str
    confidence: float
    validation_errors: list[str]
    retry_count: int
