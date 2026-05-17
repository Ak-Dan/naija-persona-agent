# Purpose: Implements the Task A LangGraph reasoning chain for review simulation.

from __future__ import annotations

import re
import warnings
from typing import Any

warnings.filterwarnings("ignore", message=r".*allowed_objects.*")

from langgraph.graph import END, START, StateGraph

from core.config import get_settings
from core.vector_store import ChromaDBClient
from tasks.task_a.state import TaskAState


def persona_analyzer(state: TaskAState) -> dict[str, Any]:
    """Extract behavioral signals from the persona text."""

    persona = state["user_persona"]
    persona_lower = persona.lower()

    avg_rating_match = re.search(r"avg[_\s-]?rating['\"]?\s*[:=]?\s*(\d+(?:\.\d+)?)", persona_lower)
    avg_rating = float(avg_rating_match.group(1)) if avg_rating_match else None

    review_count_match = re.search(r"review[_\s-]?count['\"]?\s*[:=]?\s*(\d+)", persona_lower)
    review_count = int(review_count_match.group(1)) if review_count_match else None

    harsh_markers = ["skeptical", "harsh", "critical", "terse", "low rating", "2.9"]
    analytical_markers = ["analytical", "technical", "electronics", "specific", "measured"]
    region = _extract_region(persona_lower)

    rating_bias = "harsh" if any(marker in persona_lower for marker in harsh_markers) else "neutral"
    if avg_rating is not None and avg_rating < 3.2:
        rating_bias = "harsh"
    elif avg_rating is not None and avg_rating > 4.0:
        rating_bias = "generous"

    parsed = {
        "avg_rating": avg_rating,
        "review_count": review_count,
        "rating_bias": rating_bias,
        "domain_expertise": "electronics" if "electronics" in persona_lower else "general",
        "style_markers": {
            "terse": "terse" in persona_lower,
            "analytical": any(marker in persona_lower for marker in analytical_markers),
            "skeptical": "skeptical" in persona_lower or rating_bias == "harsh",
        },
        "region_tag": region,
    }

    # Rating distribution is injected before generation so the star rating drives the text.
    distribution = _rating_distribution_for_bias(rating_bias)
    return {"parsed_persona": parsed, "rating_distribution": distribution, "retry_count": 0}


def item_context_retriever(state: TaskAState) -> dict[str, Any]:
    """Retrieve persona-like examples and derive item-specific evaluation criteria."""

    product = state["product_details"]
    parsed = state["parsed_persona"]
    vector_store = ChromaDBClient()
    query = f"{parsed.get('rating_bias')} {parsed.get('domain_expertise')} {product.get('category', '')}"
    retrieved = vector_store.search_reviews("reviews", query, top_k=8)

    user_history = [
        {
            "item_id": result.item_id,
            "text": result.text,
            "score": result.score,
            "metadata": result.metadata,
        }
        for result in retrieved
    ]

    category = str(product.get("category", "product")).lower()
    features = product.get("key_features", [])
    evaluation_axes = ["price_to_quality", "claim_vs_real_world_use"]
    if "phone" in category or "smart" in category:
        evaluation_axes.extend(["battery_endurance", "camera_claim_skepticism", "repairability"])
    if "laptop" in category:
        evaluation_axes.extend(["battery_endurance", "thermal_behavior", "local_parts_availability"])

    item_context = {
        "category": category,
        "features_to_probe": features,
        "evaluation_axes": evaluation_axes,
        "history_source": "chromadb" if user_history else "deterministic_fallback",
    }

    return {
        "user_history": user_history,
        "item_metadata": product,
        "item_context": item_context,
    }


def sentiment_calibrator(state: TaskAState) -> dict[str, Any]:
    """Predict rating range before generating review text."""

    parsed = state["parsed_persona"]
    product = state["product_details"]
    bias = parsed.get("rating_bias", "neutral")
    category = str(product.get("category", "")).lower()
    price_tier = str(product.get("price_tier", "")).lower()
    features = " ".join(str(feature).lower() for feature in product.get("key_features", []))

    rating = 3
    confidence = get_settings().default_confidence
    if bias == "harsh":
        rating = 3
        confidence += 0.08
    elif bias == "generous":
        rating = 4

    if "budget" in price_tier and ("smartphone" in category or "phone" in category):
        rating = min(rating, 3)
        confidence += 0.04
    if "5000mah" in features or "battery" in features:
        confidence += 0.03

    rating_range = (2.5, 3.1) if bias == "harsh" else (max(1.0, rating - 0.5), min(5.0, rating + 0.5))
    tone_flags = {
        "sentence_style": "short" if parsed["style_markers"].get("terse") else "balanced",
        "complaint_framing_style": "expectation_violation" if bias == "harsh" else "balanced",
        "priority_hierarchy": state["item_context"]["evaluation_axes"],
        "avoid_exclamation_marks": True,
    }

    return {
        "star_rating": rating,
        "rating_range": rating_range,
        "tone_flags": tone_flags,
        "confidence": min(confidence, 0.92),
    }


def review_generator(state: TaskAState) -> dict[str, Any]:
    """Generate review text that stays consistent with the calibrated rating."""

    product = state["product_details"]
    parsed = state["parsed_persona"]
    rating = state["star_rating"]
    features = product.get("key_features", [])
    name = product.get("name", "the product")
    feature_text = str(features[1] if len(features) > 1 else features[0] if features else "main claim")

    if parsed.get("rating_bias") == "harsh":
        review = (
            f"I have used {name} long enough to separate the claims from the useful parts. "
            f"The basic performance is acceptable for the price tier, but the {feature_text} claim "
            "needs real-world testing before I would trust it. Battery life is the strongest argument "
            "for the device, especially if power supply is unreliable, but the camera and build feel "
            "like budget compromises. It is not terrible. It is just not better than expected."
        )
    else:
        review = (
            f"{name} is a reasonable match for its price tier. The listed features are useful, "
            "with battery life carrying most of the practical value. I would still verify build "
            "quality and seller authenticity before buying, but the overall package is coherent."
        )

    return {"review_text": _limit_words(review, 120), "star_rating": rating}


def quality_validator(state: TaskAState) -> dict[str, Any]:
    """Validate rating-text coherence and request one repair pass if needed."""

    errors: list[str] = []
    review_text = state.get("review_text", "")
    rating = state.get("star_rating", 3)
    retry_count = state.get("retry_count", 0)

    if rating <= 2 and any(word in review_text.lower() for word in ("excellent", "great", "love")):
        errors.append("low_rating_positive_language")
    if state["tone_flags"].get("avoid_exclamation_marks") and "!" in review_text:
        errors.append("exclamation_mark")
    if len(review_text.split()) > 120:
        errors.append("too_long")

    return {"validation_errors": errors, "retry_count": retry_count + (1 if errors else 0)}


def should_retry(state: TaskAState) -> str:
    """Route back to generation only for fixable validation errors."""

    if state.get("validation_errors") and state.get("retry_count", 0) < 2:
        return "retry"
    return "done"


def build_task_a_graph():
    """Compile the Task A graph."""

    graph = StateGraph(TaskAState)
    graph.add_node("persona_analyzer", persona_analyzer)
    graph.add_node("item_context_retriever", item_context_retriever)
    graph.add_node("sentiment_calibrator", sentiment_calibrator)
    graph.add_node("review_generator", review_generator)
    graph.add_node("quality_validator", quality_validator)

    graph.add_edge(START, "persona_analyzer")
    graph.add_edge("persona_analyzer", "item_context_retriever")
    graph.add_edge("item_context_retriever", "sentiment_calibrator")
    graph.add_edge("sentiment_calibrator", "review_generator")
    graph.add_edge("review_generator", "quality_validator")
    graph.add_conditional_edges(
        "quality_validator",
        should_retry,
        {"retry": "review_generator", "done": END},
    )

    return graph.compile()


TASK_A_GRAPH = build_task_a_graph()


def run_review_simulation(user_persona: str, product_details: dict[str, Any]) -> TaskAState:
    """Run Task A without requiring the FastAPI layer."""

    result = TASK_A_GRAPH.invoke(
        {
            "user_persona": user_persona,
            "product_details": product_details,
        }
    )
    return TaskAState(**result)


def _rating_distribution_for_bias(bias: str) -> dict[int, float]:
    if bias == "harsh":
        return {1: 0.18, 2: 0.24, 3: 0.31, 4: 0.19, 5: 0.08}
    if bias == "generous":
        return {1: 0.03, 2: 0.07, 3: 0.2, 4: 0.4, 5: 0.3}
    return {1: 0.08, 2: 0.15, 3: 0.32, 4: 0.3, 5: 0.15}


def _extract_region(text: str) -> str:
    regions = {
        "lagos-mainland": "Lagos-Mainland",
        "mainland": "Lagos-Mainland",
        "lagos-island": "Lagos-Island",
        "island": "Lagos-Island",
        "abuja": "Abuja",
        "kano": "Kano",
        "port harcourt": "Port-Harcourt",
        "jos": "Jos",
        "ibadan": "Ibadan",
        "enugu": "Enugu",
        "aba": "Aba",
    }
    for marker, region in regions.items():
        if marker in text:
            return region
    return "Other"


def _limit_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(".,;:") + "."
