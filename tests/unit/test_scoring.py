from evalforge.schemas import EvaluationInput, RubricScores
from evalforge.scoring.engine import evaluate


def test_perfect_scores_produce_100():
    item = EvaluationInput(
        question="What is Python?",
        answer="Python is a programming language.",
        scores=RubricScores(
            correctness=5,
            relevance=5,
            clarity=5,
            completeness=5,
            instruction_following=5,
        ),
    )

    result = evaluate(item)

    assert result.overall_score == 100
    assert result.rating == "Excellent"


def test_low_scores_produce_low_rating():
    item = EvaluationInput(
        question="What is Python?",
        answer="I don't know.",
        scores=RubricScores(
            correctness=1,
            relevance=1,
            clarity=1,
            completeness=1,
            instruction_following=1,
        ),
    )

    result = evaluate(item)

    assert result.overall_score == 20
    assert result.rating == "Poor"


def test_weights_sum_to_one():
    from evalforge.scoring.engine import WEIGHTS

    assert sum(WEIGHTS.values()) == 1.0
