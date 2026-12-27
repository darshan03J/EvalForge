import json

import pytest

from evalforge.scoring.batch import (
    export_results_csv,
    export_results_json,
    parse_rows,
    process_batch,
)
from evalforge.storage import count_evaluations

CSV_CONTENT = """question,answer,reference_answer,model_name,correctness,relevance,clarity,completeness,instruction_following
What is Python?,Python is a programming language.,Python is a high-level programming language.,model-alpha,5,5,4,4,5
What is an API?,It lets software communicate.,An API allows software systems to communicate.,model-beta,4,5,4,3,4
Bad row,Missing scores here,,,,,,,
"""

JSON_CONTENT = json.dumps([
    {
        "question": "What is Python?",
        "answer": "Python is a programming language.",
        "model_name": "model-alpha",
        "scores": {"correctness": 5, "relevance": 5, "clarity": 5,
                   "completeness": 5, "instruction_following": 5},
    },
    {"question": "Broken?", "answer": "No scores at all."},
])


def test_batch_csv_with_failed_row(tmp_path):
    db_path = tmp_path / "test.db"
    outcome = process_batch(CSV_CONTENT, filename="batch.csv", db_path=db_path)
    assert outcome["summary"]["total"] == 3
    assert outcome["summary"]["succeeded"] == 2
    assert outcome["summary"]["failed"] == 1
    assert outcome["failures"][0]["row"] == 4  # header is line 1
    assert count_evaluations(db_path) == 2
    assert outcome["summary"]["average_score"] is not None


def test_batch_json_nested_scores(tmp_path):
    outcome = process_batch(JSON_CONTENT, filename="batch.json",
                            db_path=tmp_path / "test.db")
    assert outcome["summary"]["succeeded"] == 1
    assert outcome["summary"]["failed"] == 1
    assert outcome["results"][0]["result"]["overall_score"] == 100.0


def test_batch_jsonl(tmp_path):
    content = "\n".join([
        json.dumps({"question": "Q1?", "answer": "A1", "correctness": 3,
                    "relevance": 3, "clarity": 3, "completeness": 3,
                    "instruction_following": 3}),
        json.dumps({"question": "Q2?", "answer": "A2", "correctness": 4,
                    "relevance": 4, "clarity": 4, "completeness": 4,
                    "instruction_following": 4}),
    ])
    outcome = process_batch(content, filename="batch.jsonl",
                            db_path=tmp_path / "test.db")
    assert outcome["summary"]["succeeded"] == 2


def test_malformed_json_rejected():
    with pytest.raises(ValueError, match="Malformed JSON"):
        parse_rows("{not json", filename="batch.json")


def test_csv_missing_columns_rejected():
    with pytest.raises(ValueError, match="missing required column"):
        parse_rows("question,answer\nQ?,A\n", filename="batch.csv")


def test_empty_file_rejected():
    with pytest.raises(ValueError, match="empty"):
        parse_rows("   ", filename="batch.csv")


def test_unsupported_extension_rejected():
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_rows("whatever", filename="batch.txt")


def test_export_csv_and_json_content(tmp_path):
    outcome = process_batch(CSV_CONTENT, filename="batch.csv",
                            db_path=tmp_path / "test.db")
    csv_text = export_results_csv(outcome["results"])
    lines = csv_text.strip().splitlines()
    assert lines[0].startswith("id,created_at,model_name,question")
    assert len(lines) == 3  # header + 2 results
    assert "model-alpha" in csv_text

    parsed = json.loads(export_results_json(outcome["results"]))
    assert len(parsed) == 2
    assert parsed[0]["result"]["rating"] in {"Excellent", "Good"}
