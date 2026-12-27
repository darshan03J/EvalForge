"""FastAPI application for EvalForge.

Run with::

    uvicorn evalforge.api:app --reload

Interactive Swagger/OpenAPI docs are then at http://127.0.0.1:8000/docs.
The database path comes from the ``EVALFORGE_DB_PATH`` environment
variable (default ``data/evalforge.db``). No API keys are required;
scoring is rule-based weighted human rubric scoring, not an LLM judge.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse, Response

from evalforge import __version__
from evalforge.schemas import (
    BatchResponse,
    CompareRequest,
    CompareResponse,
    EvaluationInput,
    HealthResponse,
    HistoryResponse,
    StatisticsResponse,
    StoredEvaluation,
)
from evalforge.scoring.batch import (
    SUPPORTED_EXTENSIONS,
    export_results_csv,
    export_results_json,
    process_batch,
)
from evalforge.scoring.comparison import compare_evaluations, compare_models
from evalforge.scoring.engine import evaluate
from evalforge.storage import (
    count_evaluations,
    get_evaluation,
    get_statistics,
    init_db,
    list_evaluations,
    resolve_db_path,
    save_evaluation,
)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


def create_app(db_path: str | Path | None = None) -> FastAPI:
    """Create the FastAPI app. ``db_path`` overrides EVALFORGE_DB_PATH."""
    resolved_db = resolve_db_path(db_path)
    init_db(resolved_db)

    app = FastAPI(
        title="EvalForge API",
        version=__version__,
        description=(
            "AI application evaluation and model comparison platform. "
            "Scoring is deterministic rule-based weighted human rubric "
            "scoring (five criteria, 1-5), not an LLM judge. Every "
            "successful evaluation is saved to SQLite."
        ),
    )
    app.state.db_path = resolved_db

    def _all_records() -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = list_evaluations(limit=500, offset=offset, db_path=resolved_db)
            records.extend(page)
            if len(page) < 500:
                return records
            offset += 500

    @app.get("/", tags=["General"], summary="API information")
    def root() -> dict[str, Any]:
        return {
            "name": "EvalForge API",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "methodology": (
                "Rule-based weighted human rubric scoring (no LLM judge)"
            ),
        }

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["General"],
        summary="Health check",
    )
    def health() -> HealthResponse:
        init_db(resolved_db)
        return HealthResponse(
            status="ok", version=__version__, database=str(resolved_db)
        )

    @app.post(
        "/evaluate",
        response_model=StoredEvaluation,
        status_code=201,
        tags=["Evaluations"],
        summary="Evaluate one answer and save it to history",
    )
    def evaluate_one(item: EvaluationInput) -> dict[str, Any]:
        result = evaluate(item)
        saved = save_evaluation(item, result, resolved_db)
        return {
            "id": saved["id"],
            "created_at": saved["created_at"],
            "input": item.model_dump(),
            "result": result.model_dump(),
        }

    @app.get(
        "/history",
        response_model=HistoryResponse,
        tags=["Evaluations"],
        summary="List evaluation history (newest first, paginated)",
    )
    def history(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        rating: str | None = Query(default=None),
        model_name: str | None = Query(default=None),
        min_score: float | None = Query(default=None, ge=0, le=100),
    ) -> dict[str, Any]:
        total = count_evaluations(
            resolved_db, rating=rating, model_name=model_name, min_score=min_score
        )
        items = list_evaluations(
            limit=limit,
            offset=offset,
            rating=rating,
            model_name=model_name,
            min_score=min_score,
            db_path=resolved_db,
        )
        return {"total": total, "limit": limit, "offset": offset, "items": items}

    @app.get(
        "/history/{evaluation_id}",
        response_model=StoredEvaluation,
        tags=["Evaluations"],
        summary="Get one evaluation by id",
    )
    def history_item(evaluation_id: int) -> dict[str, Any]:
        record = get_evaluation(evaluation_id, resolved_db)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"Evaluation {evaluation_id} not found",
            )
        return record

    @app.post(
        "/compare",
        response_model=CompareResponse,
        tags=["Comparison"],
        summary="Compare two models by scores or by full evaluations",
        description=(
            "Score mode: send model_a, model_b, score_a, score_b. "
            "Evaluation mode: send evaluation_a and evaluation_b (full "
            "EvaluationInput objects); both are evaluated, saved to "
            "history, and compared per criterion."
        ),
    )
    def compare(request: CompareRequest) -> dict[str, Any]:
        if request.evaluation_a is not None and request.evaluation_b is not None:
            outcome = compare_evaluations(
                request.evaluation_a,
                request.evaluation_b,
                model_a=request.model_a,
                model_b=request.model_b,
            )
            saved_a = save_evaluation(
                request.evaluation_a, outcome.result_a, resolved_db
            )
            saved_b = save_evaluation(
                request.evaluation_b, outcome.result_b, resolved_db
            )
            return {
                **outcome.comparison.model_dump(),
                "criterion_differences": outcome.criterion_differences,
                "result_a": outcome.result_a.model_dump(),
                "result_b": outcome.result_b.model_dump(),
                "evaluation_id_a": saved_a["id"],
                "evaluation_id_b": saved_b["id"],
            }
        # Score mode; CompareRequest validation guarantees these are set.
        assert request.model_a and request.model_b
        assert request.score_a is not None and request.score_b is not None
        comparison = compare_models(
            request.model_a, request.model_b, request.score_a, request.score_b
        )
        return comparison.model_dump()

    @app.post(
        "/evaluate/batch",
        response_model=BatchResponse,
        tags=["Evaluations"],
        summary="Batch-evaluate an uploaded CSV, JSON or JSONL file",
        description=(
            "CSV columns: question, answer, reference_answer (optional), "
            "model_name (optional), correctness, relevance, clarity, "
            "completeness, instruction_following. JSON: a list of objects "
            "with flat score fields or a nested scores object. Max upload "
            "5 MB, max 1000 rows. Valid rows are saved; invalid rows are "
            "reported in failures with their row number."
        ),
    )
    async def evaluate_batch(file: UploadFile = File(...)) -> dict[str, Any]:
        filename = file.filename or ""
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type '{suffix or '(none)'}'. "
                    "Upload a .csv, .json or .jsonl file."
                ),
            )
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded file is larger than the 5 MB limit",
            )
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        try:
            return process_batch(content, filename=filename, db_path=resolved_db)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get(
        "/statistics",
        response_model=StatisticsResponse,
        tags=["Statistics"],
        summary="Aggregate statistics over all evaluations",
    )
    def statistics() -> dict[str, Any]:
        return get_statistics(resolved_db)

    @app.get(
        "/export/csv",
        tags=["Export"],
        summary="Download full evaluation history as CSV",
        response_class=PlainTextResponse,
    )
    def export_csv() -> Response:
        return Response(
            content=export_results_csv(_all_records()),
            media_type="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=evalforge-history.csv"
            },
        )

    @app.get(
        "/export/json",
        tags=["Export"],
        summary="Download full evaluation history as JSON",
    )
    def export_json() -> Response:
        return Response(
            content=export_results_json(_all_records()),
            media_type="application/json",
            headers={
                "Content-Disposition": "attachment; filename=evalforge-history.json"
            },
        )

    return app


app = create_app()
