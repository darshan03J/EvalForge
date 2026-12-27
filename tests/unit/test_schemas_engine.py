import pytest
from pydantic import ValidationError

from evalforge.schemas import EvaluationInput, EvaluationResult, RubricScores
from evalforge.scoring.comparison import compare_evaluations, compare_models
from evalforge.scoring.engine import evaluate, rating_for_score, reference_similarity


def make_item(**overrides):
    data = {
        "question": "What is Python?",
        "answer": "Python is a high-level programming language.",
        "reference_answer": "Python is a high-level programming language.",
        "model_name": "model-alpha",
        "scores": RubricScores(
            correctness=5, relevance=4, clarity=4, completeness=3,
            instruction_following=5,
        ),
    }
    data.update(overrides)
    return EvaluationInput(**data)


def test_whitespace_only_question_rejected():
    with pytest.raises(ValidationError):
        make_item(question="   ")


def test_empty_answer_rejected():
    with pytest.raises(ValidationError):
        make_item(answer="")


def test_text_is_stripped():
    item = make_item(question="  What is Python?  ", model_name="  model-alpha ")
    assert item.question == "What is Python?"
    assert item.model_name == "model-alpha"


def test_out_of_range_score_rejected():
    with pytest.raises(ValidationError):
        RubricScores(correctness=6, relevance=3, clarity=3, completeness=3,
                     instruction_following=3)
    with pytest.raises(ValidationError):
        RubricScores(correctness=0, relevance=3, clarity=3, completeness=3,
                     instruction_following=3)


def test_old_stored_result_still_parses():
    result = EvaluationResult(
        overall_score=80.0,
        criterion_scores={"correctness": 4},
        rating="Good",
        methodology="Weighted human rubric scoring",
    )
    assert result.explanation == ""
    assert result.reference_similarity is None


def test_engine_explanations_and_contributions():
    result = evaluate(make_item())
    assert set(result.criterion_explanations) == {
        "correctness", "relevance", "clarity", "completeness",
        "instruction_following",
    }
    assert sum(result.weighted_contributions.values()) == pytest.approx(
        result.overall_score
    )
    assert result.weighted_contributions["correctness"] == 30.0
    assert "Overall score" in result.explanation
    assert "no LLM judge" in result.methodology


def test_engine_is_deterministic():
    item = make_item()
    assert evaluate(item) == evaluate(item)


def test_reference_similarity_identical_text():
    assert reference_similarity("Python is great", "Python is great") == 1.0


def test_reference_similarity_none_without_reference():
    assert reference_similarity("anything", None) is None
    assert evaluate(make_item(reference_answer=None)).reference_similarity is None


def test_reference_similarity_unrelated_text_is_low():
    similarity = reference_similarity(
        "The capital is Canberra", "Photosynthesis uses sunlight"
    )
    assert similarity is not None and similarity < 0.3


def test_rating_bands():
    assert rating_for_score(90) == "Excellent"
    assert rating_for_score(89.99) == "Good"
    assert rating_for_score(75) == "Good"
    assert rating_for_score(60) == "Needs Improvement"
    assert rating_for_score(59.99) == "Poor"


def test_compare_evaluations_criterion_differences():
    strong = make_item()
    weak = make_item(
        model_name="model-beta",
        scores=RubricScores(correctness=2, relevance=4, clarity=2,
                            completeness=3, instruction_following=5),
    )
    outcome = compare_evaluations(strong, weak)
    assert outcome.comparison.winner == "model-alpha"
    assert outcome.criterion_differences["correctness"] == 3
    assert outcome.criterion_differences["relevance"] == 0


def test_compare_models_validates_inputs():
    with pytest.raises(ValueError):
        compare_models("", "Model B", 80, 70)
    with pytest.raises(ValueError):
        compare_models("Model A", "Model B", 101, 70)
    with pytest.raises(ValueError):
        compare_models("Model A", "Model B", 80, -1)


def test_compare_models_margins():
    assert compare_models("A", "B", 80, 76).margin == "Close"
    assert compare_models("A", "B", 80, 70).margin == "Moderate"
    assert compare_models("A", "B", 80, 60).margin == "Large"
