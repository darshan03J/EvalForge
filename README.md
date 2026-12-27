# EvalForge

**AI application evaluation and model comparison platform.**

EvalForge lets you evaluate AI model answers against a five-criterion
rubric, compare models, run batch evaluations from CSV/JSON files, and
track everything in a local SQLite history — through a FastAPI backend
and a Streamlit dashboard.

> **Honest methodology note:** EvalForge's core scoring is deterministic,
> rule-based weighted **human** rubric scoring. A human supplies 1–5
> scores for each criterion; EvalForge combines them with fixed weights
> into a 0–100 score and explains the result. It is **not** an LLM judge
> and needs no API key. An optional LLM-judge interface exists for future
> Ollama/OpenAI integration (see `app/evalforge/llm.py`), but it is not
> required and not yet implemented. Reference-answer similarity is
> lexical word overlap, not semantic understanding.

## Features

- Five-criterion rubric: correctness, relevance, clarity, completeness,
  instruction following (1–5 each, weighted, scaled to 0–100)
- Rating bands: Excellent (≥90), Good (≥75), Needs Improvement (≥60),
  Poor (<60)
- Transparent explanations: per-criterion explanation and weighted
  point contributions for every result
- Optional reference-answer lexical similarity score
- Model-to-model comparison (by overall score or full evaluations,
  with per-criterion differences)
- Batch evaluation from CSV, JSON and JSONL uploads, with per-row
  failure reporting and a batch summary
- SQLite persistence with history, pagination, filtering
  (rating / model / minimum score), statistics and trend data
- CSV and JSON export of the full history
- FastAPI backend with Swagger/OpenAPI docs
- Streamlit dashboard: overview metrics and charts, new evaluation,
  history, comparison, batch upload, export

## Architecture

```mermaid
flowchart LR
    User --> Dashboard[Streamlit dashboard]
    User --> API[FastAPI backend]
    Dashboard --> Engine[Scoring engine]
    API --> Engine
    Dashboard --> Storage[(SQLite)]
    API --> Storage
    Engine --> Schemas[Pydantic schemas]
    Batch[Batch CSV/JSON/JSONL] --> Engine
    Batch --> Storage
```

More detail: [docs/architecture.md](docs/architecture.md) ·
[docs/methodology.md](docs/methodology.md) ·
[docs/api-examples.md](docs/api-examples.md)

## Technology stack

Python 3.11+ · FastAPI · Streamlit · Pydantic · Pandas · SQLite · Pytest

## Installation

```bash
cd EvalForge
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

For tests as well: `pip install -e ".[dev]"`

## Run the API

```bash
uvicorn evalforge.api:app --reload
```

- API: http://127.0.0.1:8000
- Interactive docs (Swagger): http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## Run the dashboard

```bash
streamlit run app/evalforge/dashboard.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).
The dashboard works on its own; the API does not need to be running.

## Run the tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

## Example API requests

Evaluate one answer:

```bash
curl -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is Python?",
    "answer": "Python is a high-level programming language.",
    "reference_answer": "Python is a high-level programming language.",
    "model_name": "model-alpha",
    "scores": {
      "correctness": 5, "relevance": 5, "clarity": 4,
      "completeness": 4, "instruction_following": 5
    }
  }'
```

History, statistics, comparison, batch and export:

```bash
curl "http://127.0.0.1:8000/history?limit=10&offset=0"
curl http://127.0.0.1:8000/history/1
curl http://127.0.0.1:8000/statistics
curl -X POST http://127.0.0.1:8000/compare \
  -H "Content-Type: application/json" \
  -d '{"model_a": "model-alpha", "model_b": "model-beta",
       "score_a": 92, "score_b": 78}'
curl -X POST http://127.0.0.1:8000/evaluate/batch \
  -F "file=@datasets/sample.csv"
curl http://127.0.0.1:8000/export/csv -o evalforge-history.csv
curl http://127.0.0.1:8000/export/json -o evalforge-history.json
```

### API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/evaluate` | Evaluate one answer, save to history (201) |
| GET | `/history` | Paginated history; filters: `rating`, `model_name`, `min_score` |
| GET | `/history/{id}` | One evaluation by id (404 if missing) |
| POST | `/compare` | Compare by scores, or by two full evaluations |
| POST | `/evaluate/batch` | Batch upload CSV/JSON/JSONL (max 5 MB, 1000 rows) |
| GET | `/statistics` | Totals, average, rating distribution, per-model averages, trend |
| GET | `/export/csv` | Download history as CSV |
| GET | `/export/json` | Download history as JSON |

### Batch file format

CSV columns (see `datasets/sample.csv`):

```csv
question,answer,reference_answer,model_name,correctness,relevance,clarity,completeness,instruction_following
What is Python?,Python is a programming language.,Python is a high-level programming language.,model-alpha,5,5,4,4,5
```

JSON: a list of objects with flat score fields or a nested `scores`
object (see `datasets/sample.json`). JSONL: one such object per line
(see `datasets/sample.jsonl`). Invalid rows are reported with their row
number; valid rows are still saved.

## Configuration

No secrets are required. Optional environment variables are documented
in `.env.example`; the main one is `EVALFORGE_DB_PATH` (default
`data/evalforge.db`).

## Project structure

```
EvalForge/
├── app/evalforge/
│   ├── api.py            # FastAPI app (create_app factory + app)
│   ├── dashboard.py      # Streamlit dashboard
│   ├── dataset.py        # DatasetItem model
│   ├── llm.py            # Optional LLM judge interface (stubs)
│   ├── schemas.py        # Pydantic models
│   ├── storage.py        # SQLite persistence, statistics
│   └── scoring/
│       ├── engine.py     # Weighted rubric scoring + explanations
│       ├── comparison.py # Model comparison
│       └── batch.py      # Batch parsing, processing, export
├── datasets/             # Sample CSV / JSON / JSONL data
├── docs/                 # Architecture, methodology, API examples
├── scripts/smoke_test.py # Quick end-to-end smoke test
├── tests/unit/           # Pytest suite
├── verify_evalforge.command  # Double-click Mac verification
├── pyproject.toml
└── requirements.txt
```

## Limitations

- Scores come from a human rubric; EvalForge does not judge answer
  quality by itself.
- Reference similarity is lexical (word overlap). A correct paraphrase
  can score low; a wrong answer copying reference words can score high.
- Single-user, local-first design: SQLite, no authentication. Do not
  expose the API publicly without adding auth and rate limiting.
- Batch uploads are capped at 5 MB / 1000 rows.

## Roadmap

- Implement the Ollama judge (local, free) behind the existing
  `Judge` interface, then an optional OpenAI judge
- Semantic similarity via embeddings as an alternative signal
- Authentication and multi-user support
- Charts over time per model, and regression alerts between runs

## License

Personal portfolio project by Darshan Jadhav.
