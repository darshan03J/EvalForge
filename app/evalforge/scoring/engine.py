"""Deterministic, rule-based scoring engine.

EvalForge's core scoring is **not** an LLM judge. A human (or an upstream
system) supplies 1-5 rubric scores for five criteria; this module combines
them with fixed weights into a 0-100 overall score, classifies the rating,
and explains every part of the result. Same input, same output.

When a reference answer is provided, a lexical similarity score is also
computed (token overlap + sequence similarity). It is a surface-level
signal, not semantic understanding. See docs/methodology.md.
"""

from __future__ import annotations

import difflib
import re

from evalforge.schemas import EvaluationInput, EvaluationResult

WEIGHTS = {
    "correctness": 0.30,
    "relevance": 0.20,
    "clarity": 0.15,
    "completeness": 0.20,
    "instruction_following": 0.15,
}

METHODOLOGY = (
    "Rule-based weighted human rubric scoring (no LLM judge). "
    "Five criteria scored 1-5 by a human are combined with fixed weights "
    "and scaled to 0-100. Reference similarity, when present, is lexical "
    "token overlap, not semantic similarity."
)

_SCORE_LABELS = {5: "excellent", 4: "good", 3: "acceptable", 2: "weak", 1: "poor"}
_DESCRIPTIONS = {
    "correctness": "factual accuracy of the answer",
    "relevance": "how directly the answer addresses the question",
    "clarity": "how clearly the answer is written",
    "completeness": "how fully the answer covers what was asked",
    "instruction_following": "how well the answer follows the instructions",
}
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def rating_for_score(overall_score: float) -> str:
    """Classify a 0-100 score into a rating band."""
    if overall_score >= 90:
        return "Excellent"
    if overall_score >= 75:
        return "Good"
    if overall_score >= 60:
        return "Needs Improvement"
    return "Poor"


def _tokens(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


def reference_similarity(answer: str, reference_answer: str | None) -> float | None:
    """Lexical similarity between an answer and a reference answer.

    Average of Jaccard token-set overlap and difflib sequence similarity
    of the token lists, in 0.0-1.0. ``None`` when no reference is given.
    Word overlap only: a correct paraphrase can score low, and a wrong
    answer copying reference words can score high.
    """
    if reference_answer is None:
        return None
    answer_tokens = _tokens(answer)
    reference_tokens = _tokens(reference_answer)
    if not answer_tokens or not reference_tokens:
        return 0.0
    answer_set, reference_set = set(answer_tokens), set(reference_tokens)
    jaccard = len(answer_set & reference_set) / len(answer_set | reference_set)
    sequence = difflib.SequenceMatcher(None, answer_tokens, reference_tokens).ratio()
    return round((jaccard + sequence) / 2, 4)


def evaluate(item: EvaluationInput) -> EvaluationResult:
    """Evaluate one answer from its human rubric scores (deterministic)."""
    scores = item.scores.model_dump()
    contributions = {
        criterion: round(scores[criterion] * weight * 20, 2)
        for criterion, weight in WEIGHTS.items()
    }
    overall_score = round(sum(contributions.values()), 2)
    rating = rating_for_score(overall_score)
    similarity = reference_similarity(item.answer, item.reference_answer)

    criterion_explanations = {
        criterion: (
            f"{criterion.replace('_', ' ').title()} scored {scores[criterion]}/5 "
            f"({_SCORE_LABELS[scores[criterion]]}) for {_DESCRIPTIONS[criterion]}. "
            f"With a {int(WEIGHTS[criterion] * 100)}% weight it contributes "
            f"{contributions[criterion]:.2f} of the 100 overall points."
        )
        for criterion in WEIGHTS
    }

    strongest = max(scores, key=lambda c: scores[c])
    weakest = min(scores, key=lambda c: scores[c])
    parts = [
        f"Overall score {overall_score:.2f}/100 ({rating}).",
        f"Strongest criterion: {strongest.replace('_', ' ')} ({scores[strongest]}/5).",
        f"Weakest criterion: {weakest.replace('_', ' ')} ({scores[weakest]}/5).",
    ]
    if similarity is not None:
        parts.append(
            f"Lexical similarity to the reference answer is {similarity:.2f} "
            "(word overlap only, not semantic correctness)."
        )

    return EvaluationResult(
        overall_score=overall_score,
        criterion_scores=scores,
        rating=rating,
        methodology=METHODOLOGY,
        explanation=" ".join(parts),
        criterion_explanations=criterion_explanations,
        weighted_contributions=contributions,
        reference_similarity=similarity,
    )
