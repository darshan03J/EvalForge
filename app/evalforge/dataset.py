"""Dataset item model (question + optional reference answer).

Kept for compatibility with dataset files such as
``datasets/sample.jsonl`` that contain questions to evaluate answers
against, separate from full evaluation rows.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from evalforge.schemas import MAX_ANSWER_LENGTH, MAX_QUESTION_LENGTH


class DatasetItem(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    reference_answer: str | None = Field(default=None, max_length=MAX_ANSWER_LENGTH)

    @field_validator("question")
    @classmethod
    def _v_question(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("question must not be empty or whitespace only")
        return value

    @field_validator("reference_answer")
    @classmethod
    def _v_reference(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip() or None
        return value
