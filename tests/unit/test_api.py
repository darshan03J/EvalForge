import json

import pytest
from fastapi.testclient import TestClient

from evalforge.api import create_app

PAYLOAD = {
    "question": "What is Python?",
    "answer": "Python is a high-level programming language.",
    "reference_answer": "Python is a high-level programming language.",
    "model_name": "model-alpha",
    "scores": {"correctness": 5, "relevance": 5, "clarity": 4,
               "completeness": 4, "instruction_following": 5},
}

CSV_CONTENT = (
    "question,answer,model_name,correctness,relevance,clarity,completeness,"
    "instruction_following\n"
    "What is Python?,Python is a language.,model-alpha,5,5,5,5,5\n"
    "Bad row,No scores,,,,,,\n"
)


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path / "api-test.db"))


def test_health_and_root(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert client.get("/").status_code == 200


def test_evaluate_persists_and_history(client):
    response = client.post("/evaluate", json=PAYLOAD)
    assert response.status_code == 201
    body = response.json()
    assert body["id"] == 1
    assert body["result"]["rating"] == "Excellent"
    assert body["result"]["reference_similarity"] == 1.0

    history = client.get("/history")
    assert history.status_code == 200
    assert history.json()["total"] == 1
    assert history.json()["items"][0]["id"] == 1

    detail = client.get("/history/1")
    assert detail.status_code == 200
    assert detail.json()["input"]["question"] == "What is Python?"


def test_history_pagination_and_filters(client):
    for score in (5, 1, 4):
        payload = json.loads(json.dumps(PAYLOAD))
        payload["scores"] = {key: score for key in payload["scores"]}
        assert client.post("/evaluate", json=payload).status_code == 201
    page = client.get("/history", params={"limit": 2, "offset": 2}).json()
    assert page["total"] == 3
    assert len(page["items"]) == 1
    poor = client.get("/history", params={"rating": "Poor"}).json()
    assert poor["total"] == 1
    high = client.get("/history", params={"min_score": 75}).json()
    assert high["total"] == 2


def test_missing_evaluation_404(client):
    response = client.get("/history/999")
    assert response.status_code == 404


def test_invalid_input_422(client):
    bad = json.loads(json.dumps(PAYLOAD))
    bad["scores"]["correctness"] = 9
    assert client.post("/evaluate", json=bad).status_code == 422
    bad2 = json.loads(json.dumps(PAYLOAD))
    bad2["question"] = "   "
    assert client.post("/evaluate", json=bad2).status_code == 422


def test_compare_score_mode(client):
    response = client.post(
        "/compare",
        json={"model_a": "A", "model_b": "B", "score_a": 90, "score_b": 70},
    )
    assert response.status_code == 200
    assert response.json()["winner"] == "A"
    assert response.json()["margin"] == "Large"


def test_compare_evaluation_mode_saves_both(client):
    weaker = json.loads(json.dumps(PAYLOAD))
    weaker["model_name"] = "model-beta"
    weaker["scores"] = {key: 2 for key in weaker["scores"]}
    response = client.post(
        "/compare", json={"evaluation_a": PAYLOAD, "evaluation_b": weaker}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["winner"] == "model-alpha"
    assert body["criterion_differences"]["correctness"] == 3
    assert body["evaluation_id_a"] is not None
    assert client.get("/history").json()["total"] == 2


def test_compare_invalid_request_422(client):
    assert client.post("/compare", json={"model_a": "A"}).status_code == 422


def test_batch_csv_upload(client):
    response = client.post(
        "/evaluate/batch",
        files={"file": ("batch.csv", CSV_CONTENT, "text/csv")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["succeeded"] == 1
    assert body["summary"]["failed"] == 1
    assert client.get("/history").json()["total"] == 1


def test_batch_json_upload(client):
    content = json.dumps([PAYLOAD])
    response = client.post(
        "/evaluate/batch",
        files={"file": ("batch.json", content, "application/json")},
    )
    assert response.status_code == 200
    assert response.json()["summary"]["succeeded"] == 1


def test_batch_bad_file_rejected(client):
    wrong_type = client.post(
        "/evaluate/batch",
        files={"file": ("batch.txt", "hello", "text/plain")},
    )
    assert wrong_type.status_code == 400
    malformed = client.post(
        "/evaluate/batch",
        files={"file": ("batch.json", "{not json", "application/json")},
    )
    assert malformed.status_code == 400


def test_statistics_and_exports(client):
    assert client.post("/evaluate", json=PAYLOAD).status_code == 201
    stats = client.get("/statistics")
    assert stats.status_code == 200
    assert stats.json()["total_evaluations"] == 1
    assert stats.json()["rating_distribution"]["Excellent"] == 1

    csv_export = client.get("/export/csv")
    assert csv_export.status_code == 200
    assert "model-alpha" in csv_export.text
    assert csv_export.text.splitlines()[0].startswith("id,created_at")

    json_export = client.get("/export/json")
    assert json_export.status_code == 200
    assert len(json_export.json()) == 1
