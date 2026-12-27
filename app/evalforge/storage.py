"""SQLite persistence for evaluations.

All queries are parameterized. The default database path is
``data/evalforge.db`` (relative to the working directory) and can be
overridden with the ``EVALFORGE_DB_PATH`` environment variable, resolved
at call time. Existing databases created by older versions are migrated
in place: ``model_name``, ``overall_score`` and ``rating`` columns are
added when missing and backfilled from the stored JSON where possible.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evalforge.schemas import EvaluationInput, EvaluationResult

DEFAULT_DB = Path("data/evalforge.db")
ENV_DB_PATH = "EVALFORGE_DB_PATH"
RATINGS = ("Excellent", "Good", "Needs Improvement", "Poor")

_EXTRA_COLUMNS = {
    "model_name": "TEXT",
    "overall_score": "REAL",
    "rating": "TEXT",
}


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the database path: explicit arg, env var, then default."""
    if db_path is not None:
        return Path(db_path)
    env_value = os.environ.get(ENV_DB_PATH, "").strip()
    if env_value:
        return Path(env_value)
    return DEFAULT_DB


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    existing = {
        row["name"] for row in conn.execute("PRAGMA table_info(evaluations)")
    }
    for column, column_type in _EXTRA_COLUMNS.items():
        if column not in existing:
            # Column names/types come from the fixed dict above, never user input.
            conn.execute(f"ALTER TABLE evaluations ADD COLUMN {column} {column_type}")

    rows = conn.execute(
        "SELECT id, input_json, result_json FROM evaluations "
        "WHERE overall_score IS NULL OR rating IS NULL"
    ).fetchall()
    for row in rows:
        try:
            input_data = json.loads(row["input_json"])
            result_data = json.loads(row["result_json"])
        except (TypeError, ValueError):
            continue
        conn.execute(
            "UPDATE evaluations SET model_name = ?, overall_score = ?, rating = ? "
            "WHERE id = ?",
            (
                input_data.get("model_name"),
                result_data.get("overall_score"),
                result_data.get("rating"),
                row["id"],
            ),
        )


def init_db(db_path: str | Path | None = None) -> Path:
    """Create the database/table if needed and apply migrations."""
    path = resolve_db_path(db_path)
    with _connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                input_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                model_name TEXT,
                overall_score REAL,
                rating TEXT
            )
            """
        )
        _migrate(conn)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_evaluations_rating "
            "ON evaluations (rating)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_evaluations_model "
            "ON evaluations (model_name)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_evaluations_score "
            "ON evaluations (overall_score)"
        )
    return path


def save_evaluation(
    item: EvaluationInput,
    result: EvaluationResult,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Save one evaluation. Returns ``{"id": ..., "created_at": ...}``."""
    path = init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO evaluations
            (created_at, input_json, result_json, model_name, overall_score, rating)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                item.model_dump_json(),
                result.model_dump_json(),
                item.model_name,
                result.overall_score,
                result.rating,
            ),
        )
        evaluation_id = cursor.lastrowid
    return {"id": evaluation_id, "created_at": created_at}


def _row_to_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "input": json.loads(row["input_json"]),
        "result": json.loads(row["result_json"]),
    }


def get_evaluation(
    evaluation_id: int, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    """Return one stored evaluation by id, or ``None`` if missing."""
    path = init_db(db_path)
    with _connect(path) as conn:
        row = conn.execute(
            "SELECT id, created_at, input_json, result_json "
            "FROM evaluations WHERE id = ?",
            (evaluation_id,),
        ).fetchone()
    return _row_to_record(row) if row is not None else None


def _filter_clause(
    rating: str | None, model_name: str | None, min_score: float | None
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if rating is not None:
        clauses.append("rating = ?")
        params.append(rating)
    if model_name is not None:
        clauses.append("model_name = ?")
        params.append(model_name)
    if min_score is not None:
        if min_score < 0 or min_score > 100:
            raise ValueError("min_score must be between 0 and 100")
        clauses.append("overall_score >= ?")
        params.append(min_score)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params


def list_evaluations(
    limit: int = 50,
    db_path: str | Path | None = None,
    offset: int = 0,
    rating: str | None = None,
    model_name: str | None = None,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """List evaluations newest first, with pagination and filters."""
    if limit < 1 or limit > 500:
        raise ValueError("limit must be between 1 and 500")
    if offset < 0:
        raise ValueError("offset must be 0 or greater")
    where, params = _filter_clause(rating, model_name, min_score)
    path = init_db(db_path)
    with _connect(path) as conn:
        rows = conn.execute(
            f"SELECT id, created_at, input_json, result_json FROM evaluations "
            f"{where} ORDER BY id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
    return [_row_to_record(row) for row in rows]


def count_evaluations(
    db_path: str | Path | None = None,
    rating: str | None = None,
    model_name: str | None = None,
    min_score: float | None = None,
) -> int:
    """Count evaluations matching the optional filters."""
    where, params = _filter_clause(rating, model_name, min_score)
    path = init_db(db_path)
    with _connect(path) as conn:
        row = conn.execute(
            f"SELECT COUNT(*) AS total FROM evaluations {where}", params
        ).fetchone()
    return int(row["total"])


def get_statistics(db_path: str | Path | None = None) -> dict[str, Any]:
    """Aggregate statistics over all stored evaluations."""
    path = init_db(db_path)
    with _connect(path) as conn:
        totals = conn.execute(
            "SELECT COUNT(*) AS total, AVG(overall_score) AS average "
            "FROM evaluations"
        ).fetchone()
        rating_rows = conn.execute(
            "SELECT rating, COUNT(*) AS n FROM evaluations "
            "WHERE rating IS NOT NULL GROUP BY rating"
        ).fetchall()
        model_rows = conn.execute(
            "SELECT model_name, AVG(overall_score) AS average FROM evaluations "
            "WHERE model_name IS NOT NULL GROUP BY model_name ORDER BY model_name"
        ).fetchall()
        trend_rows = conn.execute(
            "SELECT id, created_at, overall_score, rating, model_name "
            "FROM evaluations ORDER BY id DESC LIMIT 100"
        ).fetchall()

    distribution = Counter({rating: 0 for rating in RATINGS})
    for row in rating_rows:
        distribution[row["rating"]] = int(row["n"])

    average = totals["average"]
    return {
        "total_evaluations": int(totals["total"]),
        "average_score": round(average, 2) if average is not None else None,
        "rating_distribution": dict(distribution),
        "model_averages": {
            row["model_name"]: round(row["average"], 2)
            for row in model_rows
            if row["average"] is not None
        },
        # Chronological order for charting.
        "trend": [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "overall_score": row["overall_score"],
                "rating": row["rating"],
                "model_name": row["model_name"],
            }
            for row in reversed(trend_rows)
            if row["overall_score"] is not None and row["rating"] is not None
        ],
    }
