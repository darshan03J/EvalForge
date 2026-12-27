"""Pydantic schemas for EvalForge evaluations and API payloads."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

CRITERIA = (
    "correctness",
    "relevance",
    "clarity",
    "completeness",
    "instruction_following",
)
MAX_QUESTION_LENGTH = 5_000
MAX_ANSWER_LENGTH = 20_000
MAX_MODEL_NAME_LENGTH = 100


def _clean_required(value: Any, max_length: int) -> Any:
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ValueError("value must not be empty or whitespace only")
        if len(value) > max_length:
            raise ValueError(f"value must be at most {max_length} characters")
    return value


def _clean_optional(value: Any, max_length: int) -> Any:
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        if len(value) > max_length:
            raise ValueError(f"value must be at most {max_length} characters")
    return value


class RubricScores(BaseModel):
    """Human rubric scores, each from 1 (worst) to 5 (best)."""

    correctness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    clarity: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    instruction_following: int = Field(ge=1, le=5)


class EvaluationInput(BaseModel):
    """One answer to evaluate, with its human rubric scores."""

    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    answer: str = Field(min_length=1, max_length=MAX_ANSWER_LENGTH)
    reference_answer: str | None = Field(default=None, max_length=MAX_ANSWER_LENGTH)
    model_name: str | None = Field(default=None, max_length=MAX_MODEL_NAME_LENGTH)
    scores: RubricScores

    @field_validator("question")
    @classmethod
    def _v_question(cls, value: Any) -> Any:
        return _clean_required(value, MAX_QUESTION_LENGTH)

    @field_validator("answer")
    @classmethod
    def _v_answer(cls, value: Any) -> Any:
        return _clean_required(value, MAX_ANSWER_LENGTH)

    @field_validator("reference_answer")
    @classmethod
    def _v_reference(cls, value: Any) -> Any:
        return _clean_optional(value, MAX_ANSWER_LENGTH)

    @field_validator("model_name")
    @classmethod
    def _v_model(cls, value: Any) -> Any:
        return _clean_optional(value, MAX_MODEL_NAME_LENGTH)


class EvaluationResult(BaseModel):
    """Result of evaluating one answer.

    Explanation fields have defaults so results stored by older versions
    of EvalForge (without them) still parse correctly.
    """

    overall_score: float = Field(ge=0, le=100)
    criterion_scores: dict[str, int]
    rating: str
    methodology: str
    explanation: str = ""
    criterion_explanations: dict[str, str] = Field(default_factory=dict)
    weighted_contributions: dict[str, float] = Field(default_factory=dict)
    reference_similarity: float | None = Field(default=None, ge=0, le=1)


class StoredEvaluation(BaseModel):
    id: int
    created_at: str
    input: EvaluationInput
    result: EvaluationResult


class HealthResponse(BaseModel):
    status: str
    version: str
    database: str


class HistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[StoredEvaluation]


class TrendPoint(BaseModel):
    id: int
    created_at: str
    overall_score: float
    rating: str
    model_name: str | None = None


class StatisticsResponse(BaseModel):
    total_evaluations: int
    average_score: float | None
    rating_distribution: dict[str, int]
    model_averages: dict[str, float]
    trend: list[TrendPoint]


class BatchFailure(BaseModel):
    row: int
    error: str


class BatchSummary(BaseModel):
    total: int
    succeeded: int
    failed: int
    average_score: float | None
    rating_distribution: dict[str, int]


class BatchResponse(BaseModel):
    summary: BatchSummary
    results: list[StoredEvaluation]
    failures: list[BatchFailure]


class CompareRequest(BaseModel):
    """Compare two models by overall scores OR by full evaluations.

    Score mode: ``model_a``, ``model_b``, ``score_a``, ``score_b``.
    Evaluation mode: ``evaluation_a`` and ``evaluation_b`` (full
    EvaluationInput objects); both are evaluated and saved to history.
    """

    model_a: str | None = Field(default=None, max_length=MAX_MODEL_NAME_LENGTH)
    model_b: str | None = Field(default=None, max_length=MAX_MODEL_NAME_LENGTH)
    score_a: float | None = Field(default=None, ge=0, le=100)
    score_b: float | None = Field(default=None, ge=0, le=100)
    evaluation_a: EvaluationInput | None = None
    evaluation_b: EvaluationInput | None = None

    @field_validator("model_a", "model_b")
    @classmethod
    def _v_names(cls, value: Any) -> Any:
        return _clean_optional(value, MAX_MODEL_NAME_LENGTH)

    @model_validator(mode="after")
    def _v_mode(self) -> "CompareRequest":
        score_mode = self.score_a is not None or self.score_b is not None
        eval_mode = self.evaluation_a is not None or self.evaluation_b is not None
        if score_mode and eval_mode:
            raise ValueError(
                "Provide either score_a/score_b or evaluation_a/evaluation_b, not both"
            )
        if score_mode:
            if self.score_a is None or self.score_b is None:
                raise ValueError("Both score_a and score_b are required in score mode")
            if not self.model_a or not self.model_b:
                raise ValueError("Both model_a and model_b are required in score mode")
        elif eval_mode:
            if self.evaluation_a is None or self.evaluation_b is None:
                raise ValueError(
                    "Both evaluation_a and evaluation_b are required in evaluation mode"
                )
        else:
            raise ValueError(
                "Provide either score_a/score_b with model names, "
                "or evaluation_a/evaluation_b"
            )
        return self


class CompareResponse(BaseModel):
    model_a: str
    model_b: str
    score_a: float
    score_b: float
    score_difference: float
    winner: str
    margin: str
    criterion_differences: dict[str, int] = Field(default_factory=dict)
    result_a: EvaluationResult | None = None
    result_b: EvaluationResult | None = None
    evaluation_id_a: int | None = None
    evaluation_id_b: int | None = None
