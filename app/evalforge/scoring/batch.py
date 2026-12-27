"""Batch evaluation: parse CSV/JSON/JSONL, evaluate, save, export.

Row format (CSV flat columns, or JSON objects)::

    question, answer, reference_answer (optional), model_name (optional),
    correctness, relevance, clarity, completeness, instruction_following

JSON rows may instead nest the five scores under a ``scores`` object.
Invalid rows do not stop the batch; they are reported with their row
number (CSV: file line number, header is line 1; JSON/JSONL: 1-based
item index) and the validation error.
"""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from evalforge.schemas import CRITERIA, EvaluationInput
from evalforge.scoring.engine import evaluate
from evalforge.storage import save_evaluation

MAX_BATCH_ROWS = 1000
SUPPORTED_EXTENSIONS = (".csv", ".json", ".jsonl")

EXPORT_COLUMNS = [
    "id",
    "created_at",
    "model_name",
    "question",
    "answer",
    "reference_answer",
    *CRITERIA,
    "overall_score",
    "rating",
    "reference_similarity",
]


def detect_format(filename: str | None, content: str) -> str:
    """Detect batch format from filename extension, else sniff content."""
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix == ".csv":
            return "csv"
        if suffix == ".json":
            return "json"
        if suffix == ".jsonl":
            return "jsonl"
        raise ValueError(
            f"Unsupported file type '{suffix}'. Upload a .csv, .json or .jsonl file."
        )
    stripped = content.lstrip()
    if stripped.startswith("[") or stripped.startswith("{"):
        # A single JSON document, or JSONL whose first line is an object.
        try:
            json.loads(content)
            return "json"
        except ValueError:
            return "jsonl"
    return "csv"


def _decode(content: bytes | str) -> str:
    if isinstance(content, bytes):
        try:
            return content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("File is not valid UTF-8 text") from exc
    return content


def parse_rows(content: bytes | str, filename: str | None = None) -> list[tuple[int, Any]]:
    """Parse batch content into ``(row_number, raw_row)`` pairs.

    Raises ``ValueError`` with a clear message for malformed files,
    empty files, or batches over :data:`MAX_BATCH_ROWS` rows.
    """
    text = _decode(content)
    if not text.strip():
        raise ValueError("Uploaded file is empty")
    file_format = detect_format(filename, text)

    rows: list[tuple[int, Any]] = []
    if file_format == "csv":
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row")
        headers = {name.strip() for name in reader.fieldnames if name}
        required = {"question", "answer", *CRITERIA}
        missing = sorted(required - headers)
        if missing:
            raise ValueError(
                "CSV is missing required column(s): " + ", ".join(missing)
            )
        for line_number, row in enumerate(reader, start=2):
            if row is None or all(
                value is None or str(value).strip() == "" for value in row.values()
            ):
                continue
            rows.append((line_number, {k.strip(): v for k, v in row.items() if k}))
    elif file_format == "json":
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"Malformed JSON file: {exc}") from exc
        if isinstance(data, dict):
            for key in ("evaluations", "items", "rows", "data"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
            else:
                data = [data]
        if not isinstance(data, list):
            raise ValueError("JSON batch must be a list of evaluation objects")
        rows = [(index + 1, row) for index, row in enumerate(data)]
    else:  # jsonl
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rows.append((line_number, json.loads(line)))
            except ValueError as exc:
                raise ValueError(
                    f"Malformed JSONL at line {line_number}: {exc}"
                ) from exc

    if not rows:
        raise ValueError("Uploaded file contains no evaluation rows")
    if len(rows) > MAX_BATCH_ROWS:
        raise ValueError(
            f"Batch has {len(rows)} rows; the limit is {MAX_BATCH_ROWS} rows"
        )
    return rows


def row_to_input(row: Any) -> EvaluationInput:
    """Validate one raw batch row into an EvaluationInput."""
    if not isinstance(row, dict):
        raise ValueError("row must be an object with question, answer and scores")
    data = dict(row)
    if "scores" not in data or data.get("scores") is None:
        scores: dict[str, Any] = {}
        for criterion in CRITERIA:
            if criterion not in data:
                raise ValueError(f"missing score column: {criterion}")
            scores[criterion] = data.pop(criterion)
        data["scores"] = scores
    # CSV values arrive as strings; convert score strings to ints.
    if isinstance(data.get("scores"), dict):
        converted: dict[str, Any] = {}
        for criterion, value in data["scores"].items():
            if isinstance(value, str):
                try:
                    value = int(value.strip())
                except ValueError:
                    raise ValueError(
                        f"score '{criterion}' must be an integer 1-5, got '{value}'"
                    ) from None
            converted[criterion] = value
        data["scores"] = converted
    try:
        return EvaluationInput(**data)
    except ValidationError as exc:
        messages = "; ".join(
            f"{'.'.join(str(p) for p in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        )
        raise ValueError(messages) from exc


def process_rows(
    rows: list[tuple[int, Any]], db_path: str | Path | None = None
) -> dict[str, Any]:
    """Evaluate and save each valid row; collect failures with row numbers."""
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for row_number, raw_row in rows:
        try:
            item = row_to_input(raw_row)
        except ValueError as exc:
            failures.append({"row": row_number, "error": str(exc)})
            continue
        result = evaluate(item)
        saved = save_evaluation(item, result, db_path)
        results.append(
            {
                "id": saved["id"],
                "created_at": saved["created_at"],
                "input": item.model_dump(),
                "result": result.model_dump(),
            }
        )

    scores = [record["result"]["overall_score"] for record in results]
    summary = {
        "total": len(rows),
        "succeeded": len(results),
        "failed": len(failures),
        "average_score": round(sum(scores) / len(scores), 2) if scores else None,
        "rating_distribution": dict(
            Counter(record["result"]["rating"] for record in results)
        ),
    }
    return {"summary": summary, "results": results, "failures": failures}


def process_batch(
    content: bytes | str,
    filename: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Parse, evaluate and save a whole batch file. See module docstring."""
    return process_rows(parse_rows(content, filename), db_path)


def _flatten(record: dict[str, Any]) -> dict[str, Any]:
    item = record.get("input", {})
    result = record.get("result", {})
    criterion_scores = result.get("criterion_scores", {})
    flat: dict[str, Any] = {
        "id": record.get("id"),
        "created_at": record.get("created_at"),
        "model_name": item.get("model_name"),
        "question": item.get("question"),
        "answer": item.get("answer"),
        "reference_answer": item.get("reference_answer"),
        "overall_score": result.get("overall_score"),
        "rating": result.get("rating"),
        "reference_similarity": result.get("reference_similarity"),
    }
    for criterion in CRITERIA:
        flat[criterion] = criterion_scores.get(criterion)
    return flat


def export_results_csv(records: list[dict[str, Any]]) -> str:
    """Export stored evaluation records as a CSV string."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_COLUMNS)
    writer.writeheader()
    for record in records:
        flat = _flatten(record)
        writer.writerow(
            {column: ("" if flat[column] is None else flat[column])
             for column in EXPORT_COLUMNS}
        )
    return buffer.getvalue()


def export_results_json(records: list[dict[str, Any]]) -> str:
    """Export stored evaluation records as a pretty JSON string."""
    return json.dumps(records, indent=2, ensure_ascii=False)
