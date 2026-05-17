# Purpose: Gives judges and developers the shortest path to run, inspect, and extend the application.

# Nigerian Context-Aware LLM Agent Challenge

This repository contains a runnable FastAPI and LangGraph skeleton for two independently runnable tasks:

- **Task A:** simulate a review and star rating from a user persona and product metadata.
- **Task B:** generate a ranked recommendation list with cold-start handling, Nigerian context injection, and session-aware chat.

The implementation is deliberately conservative: it runs from a cold clone without requiring a live ChromaDB instance or model downloads. External integrations are wrapped behind typed adapters in `core/`, and deterministic fallbacks keep the API usable for judging.

## Run In Under 15 Minutes

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open:

- API docs: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health check: [http://localhost:8000/health](http://localhost:8000/health)

Smoke test Task A:

```powershell
python scripts/run_task_a.py
```

Smoke test Task B:

```powershell
python scripts/run_task_b.py
```

Build a demo measurable pipeline:

```powershell
python scripts/index_corpus.py --demo
python scripts/build_bm25_index.py
python scripts/evaluate_task_a.py --max-examples 12
python scripts/evaluate_task_b.py
```

This writes normalized indexes to `data/indexed/` and metric reports to `reports/`. Both directories are ignored by git because they are generated artifacts.

## Ingest Real Data

The ingestion script accepts CSV, JSONL, NDJSON, or JSON arrays. It normalizes common Amazon, Goodreads, and Yelp field names into one schema.

```powershell
python scripts/index_corpus.py `
  --amazon data/raw/amazon_reviews.jsonl `
  --goodreads data/raw/goodreads_reviews.jsonl `
  --yelp data/raw/yelp_reviews.jsonl
```

For custom files:

```powershell
python scripts/index_corpus.py --source amazon:data/raw/my_amazon.csv --source yelp:data/raw/my_yelp.jsonl
```

Expected fields are flexible. The loader recognizes common aliases:

- user: `user_id`, `reviewerID`, `reviewer_id`
- item: `item_id`, `asin`, `product_id`, `book_id`, `business_id`
- rating: `rating`, `overall`, `stars`
- text: `review_text`, `reviewText`, `text`, `body`, `content`
- timestamp: `timestamp`, `unixReviewTime`, `review_date`, `date`

After ingestion, run:

```powershell
python scripts/build_bm25_index.py
python scripts/evaluate_task_a.py --max-examples 100
python scripts/evaluate_task_b.py
```

Task A reports RMSE, ROUGE-L F1, and an offline semantic similarity proxy. Task B reports temporal-holdout NDCG@10 and Hit Rate@10.

## Docker

```powershell
Copy-Item .env.example .env
docker build -t llm-agent-challenge .
docker run --env-file .env -p 8000:8000 llm-agent-challenge
```

## API Examples

Task A:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/simulate-review `
  -ContentType "application/json" `
  -Body '{"user_persona":"84 reviews, harsh terse analytical electronics reviewer in Lagos-Mainland","product_details":{"name":"Tecno Spark 20 Pro","category":"smartphone","price_tier":"budget","key_features":["6.78-inch display","50MP camera","5000mAh battery"]}}'
```

Task B:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/recommend `
  -ContentType "application/json" `
  -Body '{"user_persona":"Goodreads-only user in Jos with shelf tags nigerian-literature, food-memoirs, street-food-writing","context":"recommend food and electronics options with Nigerian context"}'
```

Chat:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/recommend/chat `
  -ContentType "application/json" `
  -Body '{"session_id":"judge-demo","message":"I am in Jos and I want something repairable with strong battery life"}'
```

## Folder Structure

```text
.
|-- app/
|   |-- __init__.py              # Marks the FastAPI package.
|   |-- main.py                  # Defines the HTTP application and routes.
|   `-- schemas.py               # Defines all Pydantic request and response contracts.
|-- core/
|   |-- __init__.py              # Marks shared infrastructure as an importable package.
|   |-- config.py                # Loads environment-backed runtime settings.
|   |-- embeddings.py            # Wraps embedding generation with a deterministic offline fallback.
|   |-- datasets.py              # Normalizes raw corpus files into shared index records.
|   |-- local_index.py           # Loads generated filesystem indexes for API fallback and scripts.
|   |-- llm.py                   # Wraps OpenAI calls with a safe local fallback.
|   |-- metrics.py               # Implements RMSE, ROUGE-L, semantic similarity, NDCG, and Hit Rate.
|   |-- retrieval.py             # Provides BM25, dense scoring, and RRF ranking helpers.
|   `-- vector_store.py          # Provides ChromaDB health and typed search stubs.
|-- notebooks/
|   `-- README.md                # Documents the notebook naming convention.
|-- scripts/
|   |-- build_bm25_index.py      # Serializes sparse tokens and IDF values from ingested items.
|   |-- evaluate_task_a.py       # Computes Task A RMSE, ROUGE-L, and semantic similarity.
|   |-- evaluate_task_b.py       # Computes Task B temporal-holdout NDCG@10 and Hit Rate@10.
|   |-- index_corpus.py          # Ingests Amazon, Goodreads, and Yelp raw reviews.
|   |-- run_task_a.py            # Runs Task A without the API server.
|   `-- run_task_b.py            # Runs Task B without the API server.
|-- tasks/
|   |-- __init__.py              # Marks task graphs as importable packages.
|   |-- task_a/
|   |   |-- __init__.py          # Marks Task A as an importable package.
|   |   |-- graph.py             # Defines the Task A LangGraph reasoning chain.
|   |   `-- state.py             # Defines the Task A graph state schema.
|   `-- task_b/
|       |-- __init__.py          # Marks Task B as an importable package.
|       |-- data.py              # Contains a tiny offline recommendation catalog for smoke tests.
|       |-- graph.py             # Defines the Task B LangGraph recommendation graph.
|       `-- state.py             # Defines the Task B graph state schema.
|-- tests/
|   |-- __init__.py              # Marks tests as an importable package.
|   `-- test_api_contracts.py    # Verifies endpoint contracts and graph smoke behavior.
|-- .dockerignore                # Keeps build context small and reproducible.
|-- .env.example                 # Documents required and optional environment variables.
|-- .gitignore                   # Excludes generated files, secrets, and caches.
|-- Dockerfile                   # Builds the production API container.
|-- pyproject.toml               # Stores Python tooling configuration.
`-- requirements.txt             # Pins runtime and test dependencies.
```

## Architecture Notes

- `core/` owns cross-cutting infrastructure so Task A and Task B can run independently while sharing model, retrieval, and vector database adapters.
- `Task B` implements cold-start routing directly in the graph because cold-start is an evaluated requirement, not a helper function.
- `NigerianPersonaAgent` emits structured context flags and priorities instead of surface language instructions, avoiding tokenistic prompt suffixes.
- The API returns structured IDs and scores for recommendations so NDCG@10 and Hit Rate@10 can be computed from outputs.
