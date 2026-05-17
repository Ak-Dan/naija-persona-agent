# Purpose: Runs Task B directly from the command line for judge smoke tests.

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tasks.task_b.graph import run_recommendation


if __name__ == "__main__":
    result = run_recommendation(
        session_id="cli-demo",
        user_persona=(
            "Goodreads-only user in Jos with shelf_tags: nigerian-literature, "
            "afrobeats-culture, food-memoirs, street-food-writing, travel-africa. "
            "23 books logged and no Amazon history, no Yelp history."
        ),
        context="Recommend food and practical electronics with Nigerian contextual reasoning.",
    )
    print(
        json.dumps(
            {
                "response": result["response"],
                "recommendations": result["recommendations"],
            },
            indent=2,
        )
    )
