# Purpose: Implements the Task B LangGraph recommendation graph with cold-start routing.

from __future__ import annotations

import re
import warnings
from typing import Any

warnings.filterwarnings("ignore", message=r".*allowed_objects.*")

from langgraph.graph import END, START, StateGraph

try:
    from langgraph.checkpoint.memory import MemorySaver
except ImportError:  # pragma: no cover - compatibility with newer LangGraph releases.
    from langgraph.checkpoint.memory import InMemorySaver as MemorySaver

from core.config import get_settings
from core.embeddings import EmbeddingClient
from core.retrieval import category_cap, hybrid_rank
from core.vector_store import ChromaDBClient
from tasks.task_b.data import get_recommendation_catalog
from tasks.task_b.state import TaskBState


REGION_MARKERS = {
    "lagos island": "Lagos-Island",
    "lagos-island": "Lagos-Island",
    "island": "Lagos-Island",
    "lagos mainland": "Lagos-Mainland",
    "lagos-mainland": "Lagos-Mainland",
    "mainland": "Lagos-Mainland",
    "lagos": "Lagos-Mainland",
    "abuja": "Abuja",
    "kano": "Kano",
    "port harcourt": "Port-Harcourt",
    "port-harcourt": "Port-Harcourt",
    "ibadan": "Ibadan",
    "jos": "Jos",
    "enugu": "Enugu",
    "aba": "Aba",
}


def intent_classifier(state: TaskBState) -> dict[str, Any]:
    """Determine whether the request has target-domain history or needs cold-start handling."""

    text = _combined_text(state)
    has_negative_history_marker = any(
        marker in text for marker in ("no yelp history", "no amazon history", "no purchase history")
    )
    has_target_history = any(
        marker in text
        for marker in ("amazon history", "yelp history", "purchase history", "restaurant reviews")
    )
    has_history = has_target_history and not has_negative_history_marker

    if "chat" in state.get("intent", ""):
        intent = "recommendation_chat"
    elif any(term in text for term in ("recommend", "suggest", "show me", "find")):
        intent = "recommendation"
    else:
        intent = "recommendation"

    return {
        "intent": intent,
        "has_history": has_history,
        "loop_count": state.get("loop_count", 0),
    }


def route_from_intent(state: TaskBState) -> str:
    """Route warm-start users to history retrieval and others to the cold-start handler."""

    return "history" if state.get("has_history") else "cold_start"


def history_retriever(state: TaskBState) -> dict[str, Any]:
    """Retrieve user-like history from ChromaDB when available."""

    text = _combined_text(state)
    vector_store = ChromaDBClient()
    results = vector_store.search_reviews("user_history", text, top_k=12)
    user_history = [
        {
            "item_id": result.item_id,
            "text": result.text,
            "score": result.score,
            "metadata": result.metadata,
        }
        for result in results
    ]

    preference_profile = {
        "strategy": "warm_start_history",
        "cuisine_affinity": _extract_keywords(text, ["nigerian", "west african", "jollof", "suya"]),
        "product_affinity": _extract_keywords(text, ["phone", "laptop", "power bank", "inverter"]),
        "adventurousness": "medium",
        "price_sensitivity": "derived_from_history",
        "query_terms": text,
    }

    return {
        "route": "history_retriever",
        "user_history": user_history,
        "history_richness_score": float(len(user_history)),
        "preference_profile": preference_profile,
        "needs_followup": False,
    }


def cold_start_handler(state: TaskBState) -> dict[str, Any]:
    """Implement cold-start Strategies A, B, and C with Strategy B preferred when tags are rich."""

    text = _combined_text(state)
    tags = _extract_tags(text)
    book_count = _extract_book_count(text)
    genre_diversity = len({tag.split("-")[0] for tag in tags})
    richness_score = len(tags) * 2.0 + min(book_count, 25) * 0.2 + genre_diversity

    if ("goodreads" in text or "shelf" in text or "book" in text) and richness_score >= 6:
        profile = _strategy_b_cross_domain(tags, text)
        needs_followup = False
    elif any(term in text for term in ("adventurous", "upscale", "budget", "battery", "repairable")):
        profile = _strategy_c_from_conversation(text)
        needs_followup = False
    else:
        profile = _strategy_a_demographic_prior(text)
        needs_followup = True

    return {
        "route": "cold_start_handler",
        "history_richness_score": richness_score,
        "preference_profile": profile,
        "needs_followup": needs_followup,
    }


def nigerian_persona_agent(state: TaskBState) -> dict[str, Any]:
    """Inject Nigerian reasoning context as structured flags, not surface style instructions."""

    text = _combined_text(state)
    region = _extract_region(text)
    product_category = _infer_product_category(text, state.get("preference_profile", {}))
    purchasing_power = _infer_purchasing_power(text)

    flags: dict[str, Any] = {
        "region_tag": region or "Other",
        "region_missing": region is None,
        "product_category": product_category,
        "purchasing_power_tier": purchasing_power,
        "coverage_warning": False,
        "contextual_flags": {
            "power_sensitivity": "medium",
            "authenticity_skepticism": "medium",
            "logistics_commentary_expected": False,
            "harmattan_durability_relevant": False,
            "tokunbo_comparison_relevant": False,
            "local_repairability": "medium",
            "naira_depreciation_anchoring": True,
        },
        "tone_modifiers": {
            "complaint_framing_style": "functional_failure_first",
            "priority_hierarchy": ["authenticity", "battery", "price_ratio", "repairability"],
            "vocabulary_register": "casual_precise",
            "reasoning_pattern": "test_then_assess",
        },
    }

    region_tag = flags["region_tag"]
    if region_tag == "Jos":
        flags["contextual_flags"].update(
            {
                "power_sensitivity": "critical",
                "logistics_commentary_expected": True,
                "harmattan_durability_relevant": True,
                "local_repairability": "high",
            }
        )
        flags["tone_modifiers"]["priority_hierarchy"] = [
            "battery",
            "local_repairability",
            "harmattan_durability",
            "price_ratio",
            "authenticity",
        ]
    elif region_tag in {"Kano", "Abuja"}:
        flags["contextual_flags"].update(
            {
                "power_sensitivity": "high",
                "harmattan_durability_relevant": True,
                "authenticity_skepticism": "high",
            }
        )
    elif region_tag == "Port-Harcourt":
        flags["contextual_flags"].update(
            {"power_sensitivity": "critical", "logistics_commentary_expected": True}
        )
    elif region_tag == "Other":
        flags["coverage_warning"] = True
        flags["tone_modifiers"]["priority_hierarchy"] = [
            "price_ratio",
            "authenticity",
            "battery",
            "logistics",
        ]

    # Culture affects retrieval by expanding the query, then explanation by shaping the response.
    return {"nigerian_context": flags}


def ranker_and_responder(state: TaskBState) -> dict[str, Any]:
    """Rank ten recommendations and generate a concise personalized response."""

    profile = state.get("preference_profile", {})
    nigerian_context = state.get("nigerian_context", {})
    query = _build_query(state, profile, nigerian_context)
    ranked = hybrid_rank(query, get_recommendation_catalog(), embedder=EmbeddingClient(), top_k=15)
    selected = category_cap(ranked, max_per_category=3, top_k=10)

    recommendations: list[dict[str, Any]] = []
    for rank, ranked_document in enumerate(selected, start=1):
        document = ranked_document.document
        recommendations.append(
            {
                "rank": rank,
                "item_id": document.item_id,
                "title": document.title,
                "category": document.category,
                "score": round(ranked_document.score, 4),
                "explanation": _explain(document.title, profile, nigerian_context),
                "metadata": document.metadata,
            }
        )

    response = _response_text(state, profile, nigerian_context, recommendations)
    return {
        "recommendations": recommendations,
        "response": response,
        "loop_count": state.get("loop_count", 0) + 1,
    }


def should_loop(state: TaskBState) -> str:
    """Loop once if ranking failed to produce the required ten-item output contract."""

    if len(state.get("recommendations", [])) < 10 and state.get("loop_count", 0) < 2:
        return "repair"
    return "done"


def build_task_b_graph():
    """Compile the Task B graph with an in-memory checkpointer for session state."""

    graph = StateGraph(TaskBState)
    graph.add_node("intent_classifier", intent_classifier)
    graph.add_node("history_retriever", history_retriever)
    graph.add_node("cold_start_handler", cold_start_handler)
    graph.add_node("nigerian_persona_agent", nigerian_persona_agent)
    graph.add_node("ranker_and_responder", ranker_and_responder)

    graph.add_edge(START, "intent_classifier")
    graph.add_conditional_edges(
        "intent_classifier",
        route_from_intent,
        {"history": "history_retriever", "cold_start": "cold_start_handler"},
    )
    graph.add_edge("history_retriever", "nigerian_persona_agent")
    graph.add_edge("cold_start_handler", "nigerian_persona_agent")
    graph.add_edge("nigerian_persona_agent", "ranker_and_responder")
    graph.add_conditional_edges(
        "ranker_and_responder",
        should_loop,
        {"repair": "cold_start_handler", "done": END},
    )

    return graph.compile(checkpointer=MemorySaver())


TASK_B_GRAPH = build_task_b_graph()


def run_recommendation(
    *,
    user_persona: str,
    context: str,
    session_id: str = "stateless-recommendation",
    message: str = "",
) -> TaskBState:
    """Run Task B without requiring the FastAPI layer."""

    result = TASK_B_GRAPH.invoke(
        {
            "session_id": session_id,
            "user_persona": user_persona,
            "context": context,
            "message": message,
        },
        config={"configurable": {"thread_id": session_id}},
    )
    return TaskBState(**result)


def _combined_text(state: TaskBState) -> str:
    return " ".join(
        str(state.get(field, "")) for field in ("user_persona", "context", "message")
    ).lower()


def _extract_region(text: str) -> str | None:
    for marker, region in REGION_MARKERS.items():
        if marker in text:
            return region
    return None


def _infer_product_category(text: str, profile: dict[str, Any]) -> str:
    if any(term in text for term in ("restaurant", "food", "jollof", "suya")):
        return "food"
    if any(term in text for term in ("phone", "laptop", "power bank", "electronics")):
        return "electronics"
    affinities = " ".join(str(value) for value in profile.values()).lower()
    if any(term in affinities for term in ("food", "restaurant", "street")):
        return "food"
    return "mixed"


def _infer_purchasing_power(text: str) -> str:
    if any(term in text for term in ("premium", "upscale", "high-end", "oil", "director")):
        return "mid-high"
    if any(term in text for term in ("budget", "affordable", "student", "civil service")):
        return "mid-low"
    return "unknown"


def _extract_tags(text: str) -> list[str]:
    known_tags = [
        "nigerian-literature",
        "afrobeats-culture",
        "food-memoirs",
        "street-food-writing",
        "travel-africa",
        "culinary",
        "diaspora",
        "west-african",
    ]
    tags = [tag for tag in known_tags if tag in text]
    if not tags and "tags" in text:
        rough = re.findall(r"[a-z]+(?:-[a-z]+)+", text)
        tags.extend(rough)
    return sorted(set(tags))


def _extract_book_count(text: str) -> int:
    match = re.search(r"(\d+)\s+(?:books|logged|reviews)", text)
    return int(match.group(1)) if match else 0


def _extract_keywords(text: str, keywords: list[str]) -> list[str]:
    return [keyword for keyword in keywords if keyword in text]


def _strategy_b_cross_domain(tags: list[str], text: str) -> dict[str, Any]:
    cuisine = ["Nigerian", "West African"]
    if any(tag in tags for tag in ("food-memoirs", "street-food-writing", "travel-africa")):
        cuisine.extend(["street food", "regional African"])
    return {
        "strategy": "strategy_b_cross_domain_transfer",
        "source_domain": "goodreads",
        "tags": tags,
        "cuisine_affinity": cuisine,
        "dining_style": "casual_authentic",
        "adventurousness": "high" if "travel-africa" in tags or "adventurous" in text else "medium",
        "occasion_preference": "exploratory",
        "price_sensitivity": "low" if "upscale" in text else "unknown",
        "product_affinity": ["food", "books", "electronics accessories"],
    }


def _strategy_c_from_conversation(text: str) -> dict[str, Any]:
    return {
        "strategy": "strategy_c_conversational_elicitation",
        "source_domain": "conversation",
        "cuisine_affinity": _extract_keywords(text, ["nigerian", "west african", "jollof", "suya"]),
        "product_affinity": _extract_keywords(text, ["phone", "laptop", "power bank", "inverter"]),
        "adventurousness": "high" if "adventurous" in text else "medium",
        "price_sensitivity": "high" if "budget" in text else "unknown",
        "priority": _extract_keywords(text, ["battery", "repairable", "authentic", "upscale"]),
    }


def _strategy_a_demographic_prior(text: str) -> dict[str, Any]:
    region = _extract_region(text) or "Other"
    cuisine = ["Nigerian"] if region != "Other" else ["West African", "Nigerian"]
    return {
        "strategy": "strategy_a_demographic_prior",
        "source_domain": "persona_tags",
        "cuisine_affinity": cuisine,
        "product_affinity": ["battery-focused electronics", "local market services"],
        "adventurousness": "medium",
        "price_sensitivity": "unknown",
        "priority": ["ask_city", "ask_budget_preference"],
    }


def _build_query(
    state: TaskBState,
    profile: dict[str, Any],
    nigerian_context: dict[str, Any],
) -> str:
    parts = [
        state.get("context", ""),
        state.get("message", ""),
        " ".join(str(value) for value in profile.values()),
        " ".join(nigerian_context.get("tone_modifiers", {}).get("priority_hierarchy", [])),
    ]
    flags = nigerian_context.get("contextual_flags", {})
    if flags.get("harmattan_durability_relevant"):
        parts.append("harmattan dust sealed ports durability")
    if flags.get("power_sensitivity") in {"high", "critical"}:
        parts.append("battery power bank inverter unreliable grid")
    if flags.get("local_repairability") == "high":
        parts.append("local repairability parts available market")
    if nigerian_context.get("region_tag"):
        parts.append(str(nigerian_context["region_tag"]))
    return " ".join(parts)


def _explain(title: str, profile: dict[str, Any], nigerian_context: dict[str, Any]) -> str:
    strategy = profile.get("strategy", "profile")
    region = nigerian_context.get("region_tag", "Other")
    priorities = nigerian_context.get("tone_modifiers", {}).get("priority_hierarchy", [])
    first_priority = priorities[0] if priorities else "relevance"
    return (
        f"{title} matches the {strategy} profile and is ranked with {region} context, "
        f"especially the {first_priority} priority."
    )


def _response_text(
    state: TaskBState,
    profile: dict[str, Any],
    nigerian_context: dict[str, Any],
    recommendations: list[dict[str, Any]],
) -> str:
    if not recommendations:
        return "I could not produce recommendations yet; more preference detail is needed."

    region_missing = nigerian_context.get("region_missing", False)
    needs_followup = state.get("needs_followup", False)
    lead = (
        f"I ranked {len(recommendations)} items using {profile.get('strategy', 'the available')} "
        "signal and Nigerian context flags."
    )
    if region_missing or needs_followup:
        lead += (
            " To sharpen the next pass, tell me your city and whether you care most about "
            "budget, quality, or experience."
        )
    return lead
