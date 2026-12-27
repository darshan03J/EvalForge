import pytest

from evalforge.schemas import EvaluationInput, RubricScores
from evalforge.scoring.engine import evaluate
from evalforge.storage import (
    save_evaluation,
    get_evaluation,
    list_evaluations,
)


@pytest.fixture
def sample_input():
    return EvaluationInput(
        question="What is Python?",
        answer="Python is a programming language.",
        reference_answer="Python is a high-level programming language.",
        scores=RubricScores(
            correctness=5,
            relevance=5,
            clarity=4,
            completeness=4,
            instruction_following=5,
        ),
    )


def test_save_and_retrieve_evaluation(tmp_path, sample_input):
    db_path = tmp_path / "test.db"
    result = evaluate(sample_input)

    saved = save_evaluation(sample_input, result, db_path)

    retrieved = get_evaluation(saved["id"], db_path)

    assert retrieved is not None
    assert retrieved["input"]["question"] == "What is Python?"
    assert retrieved["result"]["overall_score"] == result.overall_score


def test_list_evaluations_newest_first(tmp_path, sample_input):
    db_path = tmp_path / "test.db"
    result = evaluate(sample_input)

    first = save_evaluation(sample_input, result, db_path)
    second = save_evaluation(sample_input, result, db_path)

    history = list_evaluations(db_path=db_path)

    assert len(history) == 2
    assert history[0]["id"] == second["id"]
    assert history[1]["id"] == first["id"]


def test_missing_evaluation_returns_none(tmp_path):
    assert get_evaluation(999, tmp_path / "test.db") is None


def test_invalid_history_limit(tmp_path):
    with pytest.raises(ValueError):
        list_evaluations(limit=0, db_path=tmp_path / "test.db")
