# Purpose: Defines the FastAPI application and public endpoints for both competition tasks.

from __future__ import annotations

import hashlib

from fastapi import FastAPI

from app.schemas import (
    HealthResponse,
    RecommendChatRequest,
    RecommendChatResponse,
    RecommendRequest,
    RecommendResponse,
    RecommendationItem,
    SimulateReviewRequest,
    SimulateReviewResponse,
)
from core.config import get_settings
from core.vector_store import ChromaDBClient
from tasks.task_a.graph import run_review_simulation
from tasks.task_b.graph import run_recommendation


app = FastAPI(
    title="Nigerian Context-Aware LLM Agent Challenge API",
    version="0.1.0",
    description="Runnable FastAPI skeleton for Task A review simulation and Task B recommendation.",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report service health without making vector DB availability a hard dependency."""

    settings = get_settings()
    vector_status = ChromaDBClient(settings).health()
    return HealthResponse(
        status="ok",
        model_version=settings.embedding_model,
        vector_db_status={
            "connected": vector_status.connected,
            "status": vector_status.status,
            "detail": vector_status.detail,
        },
    )


@app.post("/simulate-review", response_model=SimulateReviewResponse)
def simulate_review(payload: SimulateReviewRequest) -> SimulateReviewResponse:
    """Run Task A as a graph so rating calibration happens before text generation."""

    result = run_review_simulation(
        user_persona=payload.user_persona,
        product_details=payload.product_details,
    )
    return SimulateReviewResponse(
        star_rating=int(result["star_rating"]),
        review_text=result["review_text"],
        confidence=float(result["confidence"]),
    )


@app.post("/recommend", response_model=RecommendResponse)
def recommend(payload: RecommendRequest) -> RecommendResponse:
    """Run Task B with a stable synthetic session ID for reproducible stateless calls."""

    session_id = _stable_session_id(payload.user_persona, payload.context)
    result = run_recommendation(
        user_persona=payload.user_persona,
        context=payload.context,
        session_id=session_id,
    )
    return RecommendResponse(
        recommendations=[RecommendationItem(**item) for item in result["recommendations"]]
    )


@app.post("/recommend/chat", response_model=RecommendChatResponse)
def recommend_chat(payload: RecommendChatRequest) -> RecommendChatResponse:
    """Run Task B in a named thread so LangGraph can checkpoint the conversation state."""

    result = run_recommendation(
        user_persona=payload.message,
        context="session-aware recommendation chat",
        message=payload.message,
        session_id=payload.session_id,
    )
    return RecommendChatResponse(
        response=result["response"],
        updated_recommendations=[
            RecommendationItem(**item) for item in result.get("recommendations", [])
        ],
    )


def _stable_session_id(*parts: str) -> str:
    """Create deterministic IDs so repeated judge calls are easy to compare."""

    raw = "|".join(parts).encode("utf-8")
    digest = hashlib.sha1(raw).hexdigest()[:16]
    return f"recommend-{digest}"
