import pytest

from evalforge.llm import NotConfiguredError, OllamaJudge, OpenAIJudge, RuleBasedJudge
from evalforge.schemas import EvaluationInput, RubricScores


def make_item():
    return EvaluationInput(
        question="What is Python?",
        answer="Python is a programming language.",
        scores=RubricScores(correctness=5, relevance=5, clarity=5,
                            completeness=5, instruction_following=5),
    )


def test_rule_based_judge_works_without_config():
    result = RuleBasedJudge().evaluate(make_item())
    assert result.overall_score == 100.0


def test_ollama_judge_unconfigured(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    with pytest.raises(NotConfiguredError):
        OllamaJudge().evaluate(make_item())


def test_openai_judge_unconfigured(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    judge = OpenAIJudge()
    assert judge.is_configured is False
    with pytest.raises(NotConfiguredError):
        judge.evaluate(make_item())
