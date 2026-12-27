"""Streamlit dashboard for EvalForge.

Run with::

    streamlit run app/evalforge/dashboard.py

The dashboard talks to the scoring engine and SQLite storage directly,
so it works whether or not the FastAPI server is running. Scoring is
rule-based weighted human rubric scoring, not an LLM judge.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from evalforge.schemas import CRITERIA, EvaluationInput, RubricScores
from evalforge.scoring.batch import (
    export_results_csv,
    export_results_json,
    process_batch,
)
from evalforge.scoring.comparison import compare_evaluations
from evalforge.scoring.engine import WEIGHTS, evaluate
from evalforge.storage import (
    count_evaluations,
    get_evaluation,
    get_statistics,
    init_db,
    list_evaluations,
    resolve_db_path,
    save_evaluation,
)

CRITERION_LABELS = {
    "correctness": "Correctness",
    "relevance": "Relevance",
    "clarity": "Clarity",
    "completeness": "Completeness",
    "instruction_following": "Instruction following",
}


def records_to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten stored evaluation records into a display table."""
    rows = []
    for record in records:
        item = record.get("input", {})
        result = record.get("result", {})
        rows.append(
            {
                "id": record.get("id"),
                "created_at": record.get("created_at"),
                "model_name": item.get("model_name") or "(unspecified)",
                "question": item.get("question"),
                "overall_score": result.get("overall_score"),
                "rating": result.get("rating"),
                "reference_similarity": result.get("reference_similarity"),
            }
        )
    return pd.DataFrame(rows)


def _all_records(db_path: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = list_evaluations(limit=500, offset=offset, db_path=db_path)
        records.extend(page)
        if len(page) < 500:
            return records
        offset += 500


def _score_sliders(prefix: str) -> RubricScores:
    values = {}
    for criterion in CRITERIA:
        values[criterion] = st.slider(
            f"{CRITERION_LABELS[criterion]} "
            f"(weight {int(WEIGHTS[criterion] * 100)}%)",
            min_value=1,
            max_value=5,
            value=3,
            key=f"{prefix}_{criterion}",
        )
    return RubricScores(**values)


def _show_result(result: Any) -> None:
    col_score, col_rating, col_similarity = st.columns(3)
    col_score.metric("Overall score", f"{result.overall_score:.2f} / 100")
    col_rating.metric("Rating", result.rating)
    if result.reference_similarity is not None:
        col_similarity.metric(
            "Reference similarity (lexical)", f"{result.reference_similarity:.2f}"
        )
    st.write(result.explanation)
    breakdown = pd.DataFrame(
        [
            {
                "Criterion": CRITERION_LABELS[criterion],
                "Score (1-5)": result.criterion_scores[criterion],
                "Weight": f"{int(WEIGHTS[criterion] * 100)}%",
                "Points contributed": result.weighted_contributions.get(criterion),
                "Explanation": result.criterion_explanations.get(criterion, ""),
            }
            for criterion in CRITERIA
        ]
    )
    st.dataframe(breakdown, use_container_width=True, hide_index=True)
    st.caption(result.methodology)


def _overview_tab(db_path: Any) -> None:
    stats = get_statistics(db_path)
    col_total, col_average = st.columns(2)
    col_total.metric("Total evaluations", stats["total_evaluations"])
    average = stats["average_score"]
    col_average.metric(
        "Average score", f"{average:.2f} / 100" if average is not None else "—"
    )
    if stats["total_evaluations"] == 0:
        st.info(
            "No evaluations yet. Use the New Evaluation tab, or upload a "
            "batch file (sample data is in the datasets/ folder)."
        )
        return

    st.subheader("Rating distribution")
    distribution = pd.DataFrame(
        {
            "Rating": list(stats["rating_distribution"].keys()),
            "Evaluations": list(stats["rating_distribution"].values()),
        }
    ).set_index("Rating")
    st.bar_chart(distribution)

    if stats["model_averages"]:
        st.subheader("Average score by model")
        model_frame = pd.DataFrame(
            {
                "Model": list(stats["model_averages"].keys()),
                "Average score": list(stats["model_averages"].values()),
            }
        ).set_index("Model")
        st.bar_chart(model_frame)

    if len(stats["trend"]) > 1:
        st.subheader("Score trend (oldest to newest)")
        trend = pd.DataFrame(stats["trend"])
        st.line_chart(trend.set_index("created_at")["overall_score"])


def _new_evaluation_tab(db_path: Any) -> None:
    st.write(
        "Enter a question, the model's answer, and your 1-5 rubric scores. "
        "EvalForge combines them with fixed weights — it does not use an "
        "LLM judge."
    )
    with st.form("new_evaluation"):
        model_name = st.text_input("Model name (optional)", placeholder="e.g. gpt-4o-mini")
        question = st.text_area("Question")
        answer = st.text_area("Model answer")
        reference = st.text_area("Reference answer (optional)")
        scores = _score_sliders("new")
        submitted = st.form_submit_button("Evaluate and save")
    if not submitted:
        return
    try:
        item = EvaluationInput(
            question=question,
            answer=answer,
            reference_answer=reference or None,
            model_name=model_name or None,
            scores=scores,
        )
    except ValidationError as exc:
        st.error("Please fix the input: " + "; ".join(e["msg"] for e in exc.errors()))
        return
    result = evaluate(item)
    saved = save_evaluation(item, result, db_path)
    st.success(f"Saved as evaluation #{saved['id']} at {saved['created_at']} (UTC).")
    _show_result(result)


def _history_tab(db_path: Any) -> None:
    col_rating, col_model, col_min = st.columns(3)
    rating = col_rating.selectbox(
        "Rating filter",
        ["All", "Excellent", "Good", "Needs Improvement", "Poor"],
    )
    model_filter = col_model.text_input("Model name filter (exact, optional)")
    min_score = col_min.number_input(
        "Minimum score (0 = no filter)", min_value=0.0, max_value=100.0, value=0.0
    )
    filters = {
        "rating": None if rating == "All" else rating,
        "model_name": model_filter.strip() or None,
        "min_score": min_score if min_score > 0 else None,
    }
    total = count_evaluations(db_path, **filters)
    records = list_evaluations(limit=500, db_path=db_path, **filters)
    st.write(f"{total} evaluation(s) match.")
    if not records:
        st.info("Nothing to show for these filters.")
        return
    st.dataframe(records_to_frame(records), use_container_width=True, hide_index=True)

    selected_id = st.selectbox(
        "View evaluation details", [record["id"] for record in records]
    )
    record = get_evaluation(int(selected_id), db_path)
    if record is None:
        st.error(f"Evaluation {selected_id} was not found.")
        return
    item = EvaluationInput(**record["input"])
    st.subheader(f"Evaluation #{record['id']} — {record['created_at']} (UTC)")
    st.write(f"**Model:** {item.model_name or '(unspecified)'}")
    st.write(f"**Question:** {item.question}")
    st.write(f"**Answer:** {item.answer}")
    if item.reference_answer:
        st.write(f"**Reference answer:** {item.reference_answer}")
    result = evaluate(item)
    # Prefer the stored result values; recomputing only fills explanations
    # for records saved by older versions.
    _show_result(result)


def _compare_tab(db_path: Any) -> None:
    st.write("Compare two models' answers to the same question.")
    question = st.text_area("Question", key="compare_question")
    reference = st.text_area("Reference answer (optional)", key="compare_reference")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Model A")
        name_a = st.text_input("Model A name", value="Model A", key="name_a")
        answer_a = st.text_area("Model A answer", key="answer_a")
        scores_a = _score_sliders("compare_a")
    with col_b:
        st.subheader("Model B")
        name_b = st.text_input("Model B name", value="Model B", key="name_b")
        answer_b = st.text_area("Model B answer", key="answer_b")
        scores_b = _score_sliders("compare_b")
    if not st.button("Compare and save both"):
        return
    try:
        item_a = EvaluationInput(
            question=question,
            answer=answer_a,
            reference_answer=reference or None,
            model_name=name_a or None,
            scores=scores_a,
        )
        item_b = EvaluationInput(
            question=question,
            answer=answer_b,
            reference_answer=reference or None,
            model_name=name_b or None,
            scores=scores_b,
        )
    except ValidationError as exc:
        st.error("Please fix the input: " + "; ".join(e["msg"] for e in exc.errors()))
        return
    outcome = compare_evaluations(item_a, item_b)
    save_evaluation(item_a, outcome.result_a, db_path)
    save_evaluation(item_b, outcome.result_b, db_path)
    comparison = outcome.comparison
    st.success(
        f"Winner: {comparison.winner} "
        f"({comparison.model_a} {comparison.score_a:.2f} vs "
        f"{comparison.model_b} {comparison.score_b:.2f}, "
        f"difference {comparison.score_difference:+.2f}, "
        f"margin: {comparison.margin}). Both evaluations were saved."
    )
    diff_frame = pd.DataFrame(
        [
            {
                "Criterion": CRITERION_LABELS[criterion],
                comparison.model_a: outcome.result_a.criterion_scores[criterion],
                comparison.model_b: outcome.result_b.criterion_scores[criterion],
                "Difference (A - B)": outcome.criterion_differences[criterion],
            }
            for criterion in CRITERIA
        ]
    )
    st.dataframe(diff_frame, use_container_width=True, hide_index=True)


def _batch_tab(db_path: Any) -> None:
    st.write(
        "Upload a CSV, JSON or JSONL file of evaluations (max 1000 rows). "
        "CSV columns: question, answer, reference_answer, model_name, "
        "correctness, relevance, clarity, completeness, "
        "instruction_following. Sample files are in the datasets/ folder."
    )
    uploaded = st.file_uploader(
        "Batch file", type=["csv", "json", "jsonl"], key="batch_upload"
    )
    if uploaded is None:
        return
    if uploaded.size > 5 * 1024 * 1024:
        st.error("File is larger than the 5 MB limit.")
        return
    if not st.button("Process batch"):
        return
    try:
        outcome = process_batch(
            uploaded.getvalue(), filename=uploaded.name, db_path=db_path
        )
    except ValueError as exc:
        st.error(f"Could not process this file: {exc}")
        return
    summary = outcome["summary"]
    col_total, col_ok, col_failed, col_avg = st.columns(4)
    col_total.metric("Rows", summary["total"])
    col_ok.metric("Succeeded", summary["succeeded"])
    col_failed.metric("Failed", summary["failed"])
    average = summary["average_score"]
    col_avg.metric(
        "Average score", f"{average:.2f}" if average is not None else "—"
    )
    if outcome["results"]:
        st.subheader("Results")
        st.dataframe(
            records_to_frame(outcome["results"]),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download batch results (CSV)",
            data=export_results_csv(outcome["results"]),
            file_name="evalforge-batch-results.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download batch results (JSON)",
            data=export_results_json(outcome["results"]),
            file_name="evalforge-batch-results.json",
            mime="application/json",
        )
    if outcome["failures"]:
        st.subheader("Failed rows")
        st.dataframe(
            pd.DataFrame(outcome["failures"]),
            use_container_width=True,
            hide_index=True,
        )


def _export_tab(db_path: Any) -> None:
    records = _all_records(db_path)
    st.write(f"{len(records)} evaluation(s) in history.")
    if not records:
        st.info("Evaluate something first, then export it here.")
        return
    st.download_button(
        "Download history (CSV)",
        data=export_results_csv(records),
        file_name="evalforge-history.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download history (JSON)",
        data=export_results_json(records),
        file_name="evalforge-history.json",
        mime="application/json",
    )


def main() -> None:
    st.set_page_config(page_title="EvalForge", page_icon="🧪", layout="wide")
    db_path = resolve_db_path()
    init_db(db_path)
    st.title("🧪 EvalForge")
    st.caption(
        "AI application evaluation and model comparison. Scoring is "
        "deterministic rule-based weighted human rubric scoring — no LLM "
        f"judge, no API key needed. Database: {db_path}"
    )
    overview, new_eval, history, compare, batch, export = st.tabs(
        [
            "Overview",
            "New Evaluation",
            "History",
            "Compare Models",
            "Batch Upload",
            "Export",
        ]
    )
    with overview:
        _overview_tab(db_path)
    with new_eval:
        _new_evaluation_tab(db_path)
    with history:
        _history_tab(db_path)
    with compare:
        _compare_tab(db_path)
    with batch:
        _batch_tab(db_path)
    with export:
        _export_tab(db_path)


if __name__ == "__main__":
    main()
