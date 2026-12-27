# API examples

Start the API first:

```bash
uvicorn evalforge.api:app --reload
```

Base URL: `http://127.0.0.1:8000` · Interactive docs:
`http://127.0.0.1:8000/docs`

## Health

```bash
curl http://127.0.0.1:8000/health
```

```json
{"status": "ok", "version": "1.0.0", "database": "data/evalforge.db"}
```

## Evaluate one answer

```bash
curl -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is Python?",
    "answer": "Python is a high-level programming language.",
    "reference_answer": "Python is a high-level programming language.",
    "model_name": "model-alpha",
    "scores": {"correctness": 5, "relevance": 5, "clarity": 4,
               "completeness": 4, "instruction_following": 5}
  }'
```

Returns HTTP 201 with the stored record: `id`, `created_at` (UTC),
`input`, and `result` (overall score, rating, per-criterion
explanations, weighted contributions, reference similarity,
methodology). Invalid input (empty text, score outside 1–5) returns
HTTP 422.

## History

```bash
curl "http://127.0.0.1:8000/history?limit=10&offset=0"
curl "http://127.0.0.1:8000/history?rating=Excellent&min_score=90"
curl "http://127.0.0.1:8000/history?model_name=model-alpha"
curl http://127.0.0.1:8000/history/1
```

`/history` returns `total`, `limit`, `offset` and `items` (newest
first). A missing id returns HTTP 404.

## Compare models

By overall scores:

```bash
curl -X POST http://127.0.0.1:8000/compare \
  -H "Content-Type: application/json" \
  -d '{"model_a": "model-alpha", "model_b": "model-beta",
       "score_a": 92, "score_b": 78}'
```

By two full evaluations (both are evaluated and saved; the response
includes per-criterion differences and the two history ids):

```bash
curl -X POST http://127.0.0.1:8000/compare \
  -H "Content-Type: application/json" \
  -d '{
    "evaluation_a": {
      "question": "What is Python?",
      "answer": "Python is a high-level programming language.",
      "model_name": "model-alpha",
      "scores": {"correctness": 5, "relevance": 5, "clarity": 5,
                 "completeness": 4, "instruction_following": 5}
    },
    "evaluation_b": {
      "question": "What is Python?",
      "answer": "Python is a snake.",
      "model_name": "model-beta",
      "scores": {"correctness": 2, "relevance": 2, "clarity": 4,
                 "completeness": 1, "instruction_following": 3}
    }
  }'
```

## Batch evaluation

```bash
curl -X POST http://127.0.0.1:8000/evaluate/batch \
  -F "file=@datasets/sample.csv"
curl -X POST http://127.0.0.1:8000/evaluate/batch \
  -F "file=@datasets/sample.json"
curl -X POST http://127.0.0.1:8000/evaluate/batch \
  -F "file=@datasets/sample.jsonl"
```

Response: `summary` (total, succeeded, failed, average score, rating
distribution), `results` (saved records) and `failures` (row number +
error). Limits: 5 MB upload (HTTP 413), 1000 rows, .csv/.json/.jsonl
only (HTTP 400 otherwise, and for malformed files).

## Statistics and export

```bash
curl http://127.0.0.1:8000/statistics
curl http://127.0.0.1:8000/export/csv -o evalforge-history.csv
curl http://127.0.0.1:8000/export/json -o evalforge-history.json
```

## Python example

```python
import requests

response = requests.post("http://127.0.0.1:8000/evaluate", json={
    "question": "What is an API?",
    "answer": "An API lets software systems communicate.",
    "model_name": "model-alpha",
    "scores": {"correctness": 5, "relevance": 5, "clarity": 4,
               "completeness": 4, "instruction_following": 5},
})
print(response.status_code, response.json()["result"]["overall_score"])
```
