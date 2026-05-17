# Purpose: Defines Pydantic request and response models for the public API.

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SimulateReviewRequest(BaseModel):
    """Request contract for Task A review simulation."""

    user_persona: str = Field(..., min_length=1)
    product_details: dict[str, Any] = Field(..., min_length=1)


class SimulateReviewResponse(BaseModel):
    """Response contract for Task A review simulation."""

    star_rating: int = Field(..., ge=1, le=5)
    review_text: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class RecommendRequest(BaseModel):
    """Request contract for Task B stateless recommendation."""

    user_persona: str = Field(..., min_length=1)
    context: str = Field(default="")


class RecommendationItem(BaseModel):
    """Single ranked recommendation item suitable for NDCG@10 and HR@10 evaluation."""

    rank: int = Field(..., ge=1, le=10)
    item_id: str
    title: str
    category: str
    score: float
    explanation: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RecommendResponse(BaseModel):
    """Response contract for Task B recommendation."""

    recommendations: list[RecommendationItem] = Field(..., min_length=10, max_length=10)


class RecommendChatRequest(BaseModel):
    """Request contract for session-aware recommendation chat."""

    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class RecommendChatResponse(BaseModel):
    """Response contract for session-aware recommendation chat."""

    response: str
    updated_recommendations: list[RecommendationItem]


class HealthResponse(BaseModel):
    """Health response for container and judge smoke checks."""

    status: str
    model_version: str
    vector_db_status: dict[str, Any]
