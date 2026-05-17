# Purpose: Smoke-tests the public API contracts and graph outputs.

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from core.metrics import hit_rate_at_k, ndcg_at_k, rmse, rouge_l_f1


client = TestClient(app)


def test_health_contract() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model_version" in body
    assert "vector_db_status" in body


def test_simulate_review_contract() -> None:
    response = client.post(
        "/simulate-review",
        json={
            "user_persona": (
                "review_count: 84, avg_rating: 2.9, categories electronics, "
                "style_markers terse analytical skeptical"
            ),
            "product_details": {
                "name": "Tecno Spark 20 Pro",
                "category": "smartphone",
                "price_tier": "budget",
                "key_features": ["6.78-inch display", "50MP camera", "5000mAh battery"],
            },
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert 1 <= body["star_rating"] <= 5
    assert body["review_text"]
    assert 0.0 <= body["confidence"] <= 1.0


def test_recommend_contract_returns_ten_items() -> None:
    response = client.post(
        "/recommend",
        json={
            "user_persona": (
                "Goodreads-only user in Jos with shelf_tags nigerian-literature, "
                "food-memoirs, street-food-writing, travel-africa and 23 books logged"
            ),
            "context": "Recommend food and electronics with Nigerian context.",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["recommendations"]) == 10
    assert body["recommendations"][0]["rank"] == 1
    assert body["recommendations"][0]["item_id"]


def test_recommend_chat_contract() -> None:
    response = client.post(
        "/recommend/chat",
        json={
            "session_id": "pytest-session",
            "message": "I am in Jos and care about battery, repairability, and budget.",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["response"]
    assert len(body["updated_recommendations"]) == 10


def test_metric_helpers_are_deterministic() -> None:
    assert rmse([3, 4], [3, 5]) == 0.7071067811865476
    assert rouge_l_f1("battery lasts well", "battery lasts all day") > 0
    assert ndcg_at_k([1, 0, 1], k=3) > 0
    assert hit_rate_at_k([0, 0, 1], k=3) == 1.0
