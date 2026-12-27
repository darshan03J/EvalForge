"""Quick end-to-end smoke test for EvalForge.

Evaluates one answer, saves it to a temporary database, reads it back,
checks statistics and a batch run. Prints PASS/FAIL and exits non-zero
on failure. Run from the project root:

    python scripts/smoke_test.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

from evalforge.schemas import EvaluationInput, RubricScores  # noqa: E402
from evalforge.scoring.batch import process_batch  # noqa: E402
from evalforge.scoring.engine import evaluate  # noqa: E402
from evalforge.storage import (  # noqa: E402
    get_evaluation,
    get_statistics,
    list_evaluations,
    save_evaluation,
)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "smoke.db"
        item = EvaluationInput(
            question="What is Python?",
            answer="Python is a high-level programming language.",
            reference_answer="Python is a high-level programming language.",
            model_name="smoke-test-model",
            scores=RubricScores(
                correctness=5, relevance=5, clarity=4,
                completeness=4, instruction_following=5,
            ),
        )
        result = evaluate(item)
        print(f"Overall score: {result.overall_score} ({result.rating})")
        print(f"Explanation: {result.explanation}")

        saved = save_evaluation(item, result, db_path)
        print(f"Saved evaluation id={saved['id']} at {saved['created_at']}")

        retrieved = get_evaluation(saved["id"], db_path)
        assert retrieved is not None, "saved evaluation could not be read back"
        assert retrieved["result"]["overall_score"] == result.overall_score
        print("Read-back from SQLite: OK")

        history = list_evaluations(db_path=db_path)
        assert len(history) == 1
        print(f"History entries: {len(history)}")

        stats = get_statistics(db_path)
        assert stats["total_evaluations"] == 1
        print(f"Statistics: total={stats['total_evaluations']} "
              f"average={stats['average_score']}")

        sample_csv = (
            Path(__file__).resolve().parent.parent / "datasets" / "sample.csv"
        )
        if sample_csv.exists():
            outcome = process_batch(
                sample_csv.read_bytes(), filename="sample.csv", db_path=db_path
            )
            summary = outcome["summary"]
            print(
                f"Batch sample.csv: {summary['succeeded']}/{summary['total']} "
                f"succeeded, {summary['failed']} failed, "
                f"average={summary['average_score']}"
            )
            assert summary["failed"] == 0

    print("SMOKE TEST PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
