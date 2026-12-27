"""Optional LLM judge interface.

EvalForge's core is rule-based weighted human rubric scoring and needs no
API key (see :class:`RuleBasedJudge`). This module defines the interface a
future LLM judge would implement, plus Ollama/OpenAI stubs that read their
configuration from environment variables only.

The stubs deliberately do not make network calls yet: using one without
configuration raises :class:`NotConfiguredError`, and using one with
configuration raises ``NotImplementedError`` until the integration is
built. No keys are hardcoded anywhere.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

from evalforge.schemas import EvaluationInput, EvaluationResult
from evalforge.scoring.engine import evaluate


class NotConfiguredError(RuntimeError):
    """Raised when an optional judge is used without its configuration."""


@runtime_checkable
class Judge(Protocol):
    """Anything that can turn an EvaluationInput into an EvaluationResult."""

    def evaluate(self, item: EvaluationInput) -> EvaluationResult:
        ...


class RuleBasedJudge:
    """The default judge: deterministic weighted human rubric scoring."""

    name = "rule-based"

    def evaluate(self, item: EvaluationInput) -> EvaluationResult:
        return evaluate(item)


class OllamaJudge:
    """Stub for a future local Ollama judge.

    Configure with ``OLLAMA_BASE_URL`` (default http://localhost:11434)
    and ``OLLAMA_MODEL``. Not implemented yet; no network calls are made.
    """

    name = "ollama"

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.base_url = base_url or os.environ.get(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        )
        self.model = model or os.environ.get("OLLAMA_MODEL")

    def evaluate(self, item: EvaluationInput) -> EvaluationResult:
        if not self.model:
            raise NotConfiguredError(
                "Ollama judge is not configured: set the OLLAMA_MODEL "
                "environment variable (and optionally OLLAMA_BASE_URL)."
            )
        raise NotImplementedError(
            "Ollama judge integration is not implemented yet; "
            "use RuleBasedJudge for the supported rule-based scoring."
        )


class OpenAIJudge:
    """Stub for a future OpenAI judge.

    Configure with ``OPENAI_API_KEY`` and ``OPENAI_MODEL`` environment
    variables. The key is read from the environment only and is never
    stored or logged. Not implemented yet; no network calls are made.
    """

    name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model or os.environ.get("OPENAI_MODEL")

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self.model)

    def evaluate(self, item: EvaluationInput) -> EvaluationResult:
        if not self.is_configured:
            raise NotConfiguredError(
                "OpenAI judge is not configured: set the OPENAI_API_KEY "
                "and OPENAI_MODEL environment variables."
            )
        raise NotImplementedError(
            "OpenAI judge integration is not implemented yet; "
            "use RuleBasedJudge for the supported rule-based scoring."
        )
