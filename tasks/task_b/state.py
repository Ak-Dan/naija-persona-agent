# Purpose: Defines the typed state carried through the Task B recommendation graph.

from __future__ import annotations

from typing import Any, TypedDict


class TaskBState(TypedDict, total=False):
    """State schema for session-aware recommendation."""

    session_id: str
    user_persona: str
    context: str
    message: str
    intent: str
    has_history: bool
    route: str
    user_history: list[dict[str, Any]]
    history_richness_score: float
    preference_profile: dict[str, Any]
    nigerian_context: dict[str, Any]
    recommendations: list[dict[str, Any]]
    response: str
    needs_followup: bool
    loop_count: int
    errors: list[str]
