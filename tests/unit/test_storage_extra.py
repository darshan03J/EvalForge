import sqlite3

import pytest

from evalforge.schemas import EvaluationInput, RubricScores
from evalforge.scoring.engine import evaluate
from evalforge.storage import (
    count_evaluations,
    get_statistics,
    list_evaluations,
    resolve_db_path,
    save_evaluation,
)


def make_item(model_name="model-alpha", score=5):
    return EvaluationInput(
        question="What is Python?",
        answer="Python is a programming language.",
        model_name=model_name,
        scores=RubricScores(
            correctness=score, relevance=score, clarity=score,
            completeness=score, instruction_following=score,
        ),
    )


def save(item, db_path):
    return save_evaluation(item, evaluate(item), db_path)


def test_pagination(tmp_path):
    db_path = tmp_path / "test.db"
    for _ in range(5):
        save(make_item(), db_path)
    page1 = list_evaluations(limit=2, offset=0, db_path=db_path)
    page2 = list_evaluations(limit=2, offset=2, db_path=db_path)
    assert [r["id"] for r in page1] == [5, 4]
    assert [r["id"] for r in page2] == [3, 2]
    assert count_evaluations(db_path) == 5


def test_filters(tmp_path):
    db_path = tmp_path / "test.db"
    save(make_item("model-alpha", 5), db_path)   # 100 Excellent
    save(make_item("model-beta", 1), db_path)    # 20 Poor
    save(make_item("model-beta", 4), db_path)    # 80 Good
    assert len(list_evaluations(db_path=db_path, rating="Poor")) == 1
    assert len(list_evaluations(db_path=db_path, model_name="model-beta")) == 2
    assert len(list_evaluations(db_path=db_path, min_score=75)) == 2
    assert count_evaluations(db_path, model_name="model-beta") == 2
    with pytest.raises(ValueError):
        list_evaluations(db_path=db_path, min_score=101)


def test_statistics(tmp_path):
    db_path = tmp_path / "test.db"
    empty = get_statistics(db_path)
    assert empty["total_evaluations"] == 0
    assert empty["average_score"] is None

    save(make_item("model-alpha", 5), db_path)
    save(make_item("model-beta", 1), db_path)
    stats = get_statistics(db_path)
    assert stats["total_evaluations"] == 2
    assert stats["average_score"] == 60.0
    assert stats["rating_distribution"]["Excellent"] == 1
    assert stats["rating_distribution"]["Poor"] == 1
    assert stats["model_averages"] == {"model-alpha": 100.0, "model-beta": 20.0}
    assert [point["id"] for point in stats["trend"]] == [1, 2]


def test_env_var_db_path(tmp_path, monkeypatch):
    env_db = tmp_path / "env.db"
    monkeypatch.setenv("EVALFORGE_DB_PATH", str(env_db))
    assert resolve_db_path() == env_db
    item = make_item()
    saved = save_evaluation(item, evaluate(item))  # no db_path -> env var
    assert saved["id"] == 1
    assert env_db.exists()


def test_migration_from_old_schema(tmp_path):
    db_path = tmp_path / "old.db"
    item = make_item()
    result = evaluate(item)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE evaluations (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "created_at TEXT NOT NULL, input_json TEXT NOT NULL, "
            "result_json TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO evaluations (created_at, input_json, result_json) "
            "VALUES (?, ?, ?)",
            ("2026-01-01T00:00:00+00:00",
             item.model_dump_json(), result.model_dump_json()),
        )
    records = list_evaluations(db_path=db_path, rating="Excellent")
    assert len(records) == 1
    assert records[0]["result"]["overall_score"] == 100.0
    with sqlite3.connect(db_path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(evaluations)")}
    assert {"model_name", "overall_score", "rating"} <= columns


def test_sql_injection_attempt_is_safe(tmp_path):
    db_path = tmp_path / "test.db"
    save(make_item(), db_path)
    hostile = "x'; DROP TABLE evaluations; --"
    assert list_evaluations(db_path=db_path, model_name=hostile) == []
    assert count_evaluations(db_path) == 1
