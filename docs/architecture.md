# EvalForge architecture

EvalForge is a small, local-first Python application. The same core
(schemas, scoring engine, storage) is shared by two front ends: a
FastAPI HTTP API and a Streamlit dashboard. Neither front end contains
scoring logic of its own.

```mermaid
flowchart TD
    subgraph Front ends
        API[evalforge.api<br/>FastAPI]
        Dash[evalforge.dashboard<br/>Streamlit]
    end
    subgraph Core
        Schemas[evalforge.schemas<br/>Pydantic models]
        Engine[evalforge.scoring.engine<br/>weighted rubric scoring]
        Compare[evalforge.scoring.comparison]
        Batch[evalforge.scoring.batch<br/>CSV/JSON/JSONL + export]
        LLM[evalforge.llm<br/>optional judge interface]
        Storage[evalforge.storage]
    end
    DB[(SQLite<br/>data/evalforge.db)]
    API --> Engine
    API --> Compare
    API --> Batch
    API --> Storage
    Dash --> Engine
    Dash --> Compare
    Dash --> Batch
    Dash --> Storage
    Engine --> Schemas
    Batch --> Engine
    Batch --> Storage
    LLM -. future .-> Engine
    Storage --> DB
```

## Modules

| Module | Responsibility |
|---|---|
| `schemas.py` | Pydantic models: rubric scores, evaluation input/result, API request/response models. Validation and text cleaning live here. |
| `scoring/engine.py` | Deterministic weighted scoring, rating bands, explanations, lexical reference similarity. |
| `scoring/comparison.py` | Compare two models by overall score or by two full evaluations (per-criterion differences). |
| `scoring/batch.py` | Parse CSV/JSON/JSONL, validate rows, evaluate + save, collect failures, export CSV/JSON. |
| `storage.py` | SQLite persistence: init + migration, save/get/list with pagination and filters, count, statistics. Parameterized queries only. |
| `dataset.py` | `DatasetItem` (question + optional reference answer) for dataset files. |
| `llm.py` | `Judge` protocol, `RuleBasedJudge`, and Ollama/OpenAI stubs configured only via environment variables. |
| `api.py` | FastAPI app. `create_app(db_path)` factory (used by tests with a temp DB) plus module-level `app` for uvicorn. |
| `dashboard.py` | Streamlit UI with Overview, New Evaluation, History, Compare, Batch and Export tabs. Talks to the core directly. |

## Data flow: single evaluation

1. Input is validated by `EvaluationInput` (non-empty stripped text,
   scores 1–5, length limits).
2. `engine.evaluate()` computes weighted contributions, the 0–100
   overall score, the rating, explanations, and optional lexical
   reference similarity.
3. `storage.save_evaluation()` inserts the input and result as JSON,
   plus indexed `model_name`, `overall_score` and `rating` columns for
   fast filtering and statistics.
4. The API returns the stored record (id, UTC timestamp, input, result)
   with HTTP 201; the dashboard shows the same result with a breakdown.

## Database

One table, `evaluations`:

| Column | Notes |
|---|---|
| `id` | Integer primary key, autoincrement |
| `created_at` | UTC ISO-8601 timestamp |
| `input_json` | Full `EvaluationInput` as JSON |
| `result_json` | Full `EvaluationResult` as JSON |
| `model_name` | Indexed, for filtering/statistics |
| `overall_score` | Indexed |
| `rating` | Indexed |

Databases created by older versions (without the last three columns)
are migrated automatically on startup and backfilled from the stored
JSON. The path defaults to `data/evalforge.db` and can be overridden
with the `EVALFORGE_DB_PATH` environment variable.

## Security notes

- No API keys or secrets in code; optional judge config comes from
  environment variables only.
- All SQL is parameterized.
- Batch uploads: extension allow-list (.csv/.json/.jsonl), 5 MB size
  limit (HTTP 413), 1000-row limit, UTF-8 decoding, per-row validation.
- No authentication: this is a local, single-user tool. Add auth before
  exposing it on a network.
