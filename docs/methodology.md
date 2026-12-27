# Evaluation methodology

## What EvalForge does — and does not do

EvalForge combines **human** rubric scores into an overall score. A
human (or an upstream system) reads the question and answer and scores
five criteria from 1 to 5. EvalForge then does the maths
deterministically and explains it.

EvalForge does **not** use an LLM judge in its core, and it does not
decide by itself whether an answer is correct. An optional judge
interface (`app/evalforge/llm.py`) exists so an Ollama or OpenAI judge
can be added later without changing the rest of the system.

## Criteria and weights

| Criterion | Weight | What it measures |
|---|---:|---|
| Correctness | 30% | Factual accuracy of the answer |
| Relevance | 20% | How directly the answer addresses the question |
| Completeness | 20% | How fully the answer covers what was asked |
| Clarity | 15% | How clearly the answer is written |
| Instruction following | 15% | How well the answer follows the instructions |

Each criterion is scored 1 (poor) to 5 (excellent).

## Overall score

```
overall = 20 × (0.30·correctness + 0.20·relevance + 0.15·clarity
              + 0.20·completeness + 0.15·instruction_following)
```

This scales the weighted 1–5 average to 0–100. Every result includes
the exact points each criterion contributed, so the score can always be
checked by hand. The same input always produces the same output.

## Rating bands

| Overall score | Rating |
|---:|---|
| 90–100 | Excellent |
| 75–89.99 | Good |
| 60–74.99 | Needs Improvement |
| Below 60 | Poor |

## Reference-answer similarity

When a reference answer is provided, EvalForge also reports a
similarity score between 0 and 1:

- Tokenize both texts (lowercase alphanumeric words).
- Jaccard overlap of the two token sets.
- `difflib` sequence similarity of the two token lists.
- Report the average of the two.

**Limitations:** this is lexical (word-level) similarity, not semantic
understanding.

- A correct paraphrase using different words can score low.
- A wrong answer that copies reference wording can score high.
- It ignores negation, numbers in context, and factual claims.

Use it as a quick surface signal next to the human rubric scores, never
as a correctness verdict on its own.

## Model comparison

Two models can be compared by overall score, or by two full
evaluations. The margin is classified as Close (< 5 points), Moderate
(5–14.99) or Large (≥ 15). Full-evaluation comparison also reports the
per-criterion score difference (A − B), which shows *where* one model
is stronger, not just by how much overall.

## Batch evaluation

Batch files (CSV/JSON/JSONL) go through exactly the same validation and
scoring as single evaluations. Invalid rows are reported with their row
number and error; valid rows are saved individually, so batch results
appear in history and statistics like any other evaluation.
