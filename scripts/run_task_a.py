# Purpose: Runs Task A directly from the command line for judge smoke tests.

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tasks.task_a.graph import run_review_simulation


if __name__ == "__main__":
    result = run_review_simulation(
        user_persona=(
            "review_count: 84, avg_rating: 2.9, categories: restaurants and electronics, "
            "style_markers: terse, analytical, skeptical, region Lagos-Mainland"
        ),
        product_details={
            "name": "Tecno Spark 20 Pro",
            "category": "smartphone",
            "price_tier": "budget",
            "key_features": ["6.78-inch display", "50MP camera", "5000mAh battery"],
        },
    )
    print(
        json.dumps(
            {
                "star_rating": result["star_rating"],
                "review_text": result["review_text"],
                "confidence": result["confidence"],
            },
            indent=2,
        )
    )
