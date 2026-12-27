"""Model-to-model comparison, by overall score or by full evaluations."""

from __future__ import annotations

from pydantic import BaseModel, Field

from evalforge.schemas import EvaluationInput, EvaluationResult
from evalforge.scoring.engine import evaluate


class ModelComparison(BaseModel):
    model_a: str
    model_b: str
    score_a: float = Field(ge=0, le=100)
    score_b: float = Field(ge=0, le=100)
    score_difference: float
    winner: str
    margin: str


class EvaluationComparison(BaseModel):
    """Comparison of two full evaluations, including per-criterion gaps."""

    comparison: ModelComparison
    result_a: EvaluationResult
    result_b: EvaluationResult
    criterion_differences: dict[str, int]


def _validate_name(name: str, label: str) -> str:
    cleaned = name.strip() if isinstance(name, str) else ""
    if not cleaned:
        raise ValueError(f"{label} must be a non-empty model name")
    return cleaned


def _validate_score(score: float, label: str) -> float:
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        raise ValueError(f"{label} must be a number between 0 and 100")
    if score < 0 or score > 100:
        raise ValueError(f"{label} must be between 0 and 100")
    return float(score)


def compare_models(
    model_a: str,
    model_b: str,
    score_a: float,
    score_b: float,
) -> ModelComparison:
    """Compare two models by their overall 0-100 scores."""
    model_a = _validate_name(model_a, "model_a")
    model_b = _validate_name(model_b, "model_b")
    score_a = _validate_score(score_a, "score_a")
    score_b = _validate_score(score_b, "score_b")

    difference = round(score_a - score_b, 2)
    if difference > 0:
        winner = model_a
    elif difference < 0:
        winner = model_b
    else:
        winner = "Tie"

    if abs(difference) < 5:
        margin = "Close"
    elif abs(difference) < 15:
        margin = "Moderate"
    else:
        margin = "Large"

    return ModelComparison(
        model_a=model_a,
        model_b=model_b,
        score_a=score_a,
        score_b=score_b,
        score_difference=difference,
        winner=winner,
        margin=margin,
    )


def compare_evaluations(
    item_a: EvaluationInput,
    item_b: EvaluationInput,
    model_a: str | None = None,
    model_b: str | None = None,
) -> EvaluationComparison:
    """Evaluate two answers and compare them criterion by criterion.

    Model names default to each input's ``model_name``, then to
    ``"Model A"`` / ``"Model B"``.
    """
    result_a = evaluate(item_a)
    result_b = evaluate(item_b)
    comparison = compare_models(
        model_a or item_a.model_name or "Model A",
        model_b or item_b.model_name or "Model B",
        result_a.overall_score,
        result_b.overall_score,
    )
    criterion_differences = {
        criterion: result_a.criterion_scores[criterion]
        - result_b.criterion_scores[criterion]
        for criterion in result_a.criterion_scores
    }
    return EvaluationComparison(
        comparison=comparison,
        result_a=result_a,
        result_b=result_b,
        criterion_differences=criterion_differences,
    )
