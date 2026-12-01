"""M7: question -> SQL -> guardrail -> execution -> validation -> confidence, over HTTP.

    uvicorn app.api:app                 # LLM_PROVIDER / key from .env, DB from T2S_DB_PATH
    open http://localhost:8000/docs     # OpenAPI docs

Endpoints
---------
* ``POST /v1/query``: answer a question. Always HTTP 200 for a handled outcome; the
  ``status`` field says which one (see ``Pipeline.answer``).
* ``GET /v1/schema``: tables, columns, keys, sample values and the glossary.
* ``GET /v1/history?session_id=...``: this session's past questions, newest first.

Outcomes (``QueryStatus``)
--------------------------
* ``clarification``: the generator returned a ``Clarification``.
* ``blocked``: a refusal (``Unanswerable`` whose reason starts with ``"Refused: "``,
  see ``generator.is_refusal``) or a guardrail block.
* ``unanswerable``: any other ``Unanswerable``.
* ``low_confidence``: the query ran, but the composite confidence is below
  ``confidence.LOW_CONFIDENCE_THRESHOLD``. The result is still returned. When an
  independently written query disagreed, ``alternative`` holds its SQL and result.
* ``ok``: the query ran and the confidence is high enough.
* ``error``: generation failed, or the database rejected or timed out the SQL.

Errors never leak: the caller gets a fixed message, never a stack trace or a raw
database error. Details go to the ``app.api`` logger (and the executor's audit log).

Database access
---------------
DuckDB refuses a second connection to the same file, in the same process, with different
settings. The executor opens the file ``read_only=True`` with ``HARDENED_DUCKDB_CONFIG``;
``load_schema`` opens it with exactly the same settings (through duckdb_engine's
``ConnectionWrapper``, so duckdb_engine does not add its own ``custom_user_agent``), so the
two can coexist in either order.
"""
from __future__ import annotations

import logging
import os
import threading
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
from duckdb_engine import ConnectionWrapper
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from app.confidence import DEFAULT_THRESHOLDS, LOW_CONFIDENCE_THRESHOLD, is_low, score
from app.contracts import (
    Clarification,
    ExecutionResult,
    GuardrailResult,
    QueryRequest,
    QueryResponse,
    QueryStatus,
    Unanswerable,
    ValidationReport,
    Violation,
)
from app.executor import DEFAULT_DB_PATH, HARDENED_DUCKDB_CONFIG, Executor
from app.generator import Generator, is_refusal
from app.guardrails import SCAN_ESTIMATE
from app.llm import LLMClient
from app.schema import Schema, Table, introspect
from app.validator import DataProfile, Thresholds, Validator, suspicion_reasons

logger = logging.getLogger(__name__)

API_VERSION = "1.0.0"
MAX_SESSION_ID_LEN = 128

# Fixed caller-facing messages. Never put exception text in a response.
MSG_GENERATION_FAILED = "Could not generate SQL for this question. Try rephrasing it."
MSG_DB_REJECTED = "The generated SQL could not be run against the database."
MSG_TIMEOUT = "The query took too long and was stopped."
MSG_INTERNAL = "Something went wrong while answering this question."
MSG_VALIDATION_FAILED = "validation: the hallucination checks could not run"

_SCAN_FAILED_PREFIX = "scan estimate failed"


# ---------------------------------------------------------------------------
# response models (extend the contracts; the contracts themselves are unchanged)
# ---------------------------------------------------------------------------
class AlternativeResult(BaseModel):
    """The independently written second query, shown when its result disagrees."""

    sql: str
    result: ExecutionResult
    divergence: str | None = Field(default=None, description="How the two results differ.")


class QueryResult(QueryResponse):
    """``QueryResponse`` plus the session, the second query and the suspicion reasons."""

    session_id: str | None = None
    alternative: AlternativeResult | None = None
    reasons: list[str] = Field(
        default_factory=list,
        description="Why the answer may be wrong (from the hallucination checks).")


class HistoryEntry(BaseModel):
    id: str
    timestamp: datetime
    question: str
    status: QueryStatus
    sql: str | None = None
    confidence: float | None = Field(default=None, description="Overall confidence.")
    row_count: int | None = None


class HistoryResponse(BaseModel):
    session_id: str
    entries: list[HistoryEntry] = Field(description="Newest first.")


class SchemaResponse(BaseModel):
    tables: list[Table]
    glossary: dict[str, str]


class ErrorResponse(BaseModel):
    detail: str


# ---------------------------------------------------------------------------
# database helpers
# ---------------------------------------------------------------------------
def read_only_engine(db_path: str | Path):
    """SQLAlchemy engine on ``db_path`` with the executor's exact read-only settings."""
    path = str(db_path)

    def connect() -> ConnectionWrapper:
        return ConnectionWrapper(duckdb.connect(path, read_only=True,
                                                config=dict(HARDENED_DUCKDB_CONFIG)))

    return create_engine("duckdb://", creator=connect, poolclass=NullPool)


def load_schema(db_path: str | Path = DEFAULT_DB_PATH) -> Schema:
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m scripts.seed_db`")
    engine = read_only_engine(path)
    try:
        return introspect(engine)
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------
def _scan_failed(v: Violation) -> bool:
    """A failed EXPLAIN: the database rejected the SQL (bad column, type error)."""
    return v.rule == SCAN_ESTIMATE and v.detail.startswith(_SCAN_FAILED_PREFIX)


def _public_guardrail(g: GuardrailResult) -> GuardrailResult:
    """Drop raw database error text from failed scan estimates."""
    return g.model_copy(update={"violations": [
        Violation(rule=v.rule, detail=_SCAN_FAILED_PREFIX) if _scan_failed(v) else v
        for v in g.violations]})


class Pipeline:
    """Generator -> guardrail + executor -> validator -> confidence."""

    def __init__(self, generator: Generator, executor: Executor, validator: Validator, *,
                 threshold: float = LOW_CONFIDENCE_THRESHOLD,
                 thresholds: Thresholds = DEFAULT_THRESHOLDS) -> None:
        self.generator = generator
        self.executor = executor
        self.validator = validator
        self.threshold = threshold
        self.thresholds = thresholds

    @property
    def schema(self) -> Schema:
        return self.generator.schema

    def close(self) -> None:
        self.executor.close()

    def answer(self, question: str) -> QueryResult:
        """Run the whole pipeline. Never raises for a bad question, bad SQL or LLM failure."""
        try:
            gen = self.generator.generate(question)
        except Exception:
            logger.exception("generation failed for question %r", question)
            return QueryResult(status=QueryStatus.ERROR, question=question,
                               error=MSG_GENERATION_FAILED)

        if isinstance(gen, Clarification):
            return QueryResult(status=QueryStatus.CLARIFICATION, question=question,
                               clarification=gen)
        if isinstance(gen, Unanswerable):
            status = QueryStatus.BLOCKED if is_refusal(gen) else QueryStatus.UNANSWERABLE
            return QueryResult(status=status, question=question, unanswerable=gen)

        base: dict[str, Any] = {"question": question, "sql": gen.sql,
                                "explanation": gen.explanation or None}
        run = self.executor.run(gen.sql, question=question)
        guard = _public_guardrail(run.guardrail)

        if not run.guardrail.allowed:
            if all(_scan_failed(v) for v in run.guardrail.violations):
                logger.warning("database rejected generated SQL: %s",
                               "; ".join(v.detail for v in run.guardrail.violations))
                return QueryResult(status=QueryStatus.ERROR, error=MSG_DB_REJECTED,
                                   guardrail=guard, **base)
            return QueryResult(status=QueryStatus.BLOCKED, guardrail=guard, **base)

        if run.result is None:
            logger.warning("execution failed: %s", run.error)
            msg = MSG_TIMEOUT if "timeout" in (run.error or "").lower() else MSG_DB_REJECTED
            return QueryResult(status=QueryStatus.ERROR, error=msg, guardrail=guard, **base)

        try:
            outcome = self.validator.validate_detailed(question, gen.sql, run.result)
        except Exception:
            logger.exception("validation failed for %r", gen.sql)
            return QueryResult(status=QueryStatus.LOW_CONFIDENCE, result=run.result,
                               guardrail=guard, reasons=[MSG_VALIDATION_FAILED], **base)

        report: ValidationReport = outcome.report
        confidence = score(report, thresholds=self.thresholds)
        alternative = None
        if report.multiquery_agree is False and outcome.alt_result is not None and report.alt_sql:
            alternative = AlternativeResult(sql=report.alt_sql, result=outcome.alt_result,
                                            divergence=outcome.divergence)
        status = QueryStatus.LOW_CONFIDENCE if is_low(confidence, self.threshold) \
            else QueryStatus.OK
        return QueryResult(status=status, result=run.result, confidence=confidence,
                           validation=report, guardrail=guard, alternative=alternative,
                           reasons=suspicion_reasons(report, self.thresholds), **base)


def build_pipeline(llm: LLMClient, db_path: str | Path = DEFAULT_DB_PATH, *,
                   audit_log: str | Path | None = None,
                   threshold: float = LOW_CONFIDENCE_THRESHOLD) -> Pipeline:
    """Schema, read-only executor, data profile, generator and validator for ``db_path``."""
    schema = load_schema(db_path)
    executor = Executor(db_path, audit_log=audit_log)
    try:
        profile = DataProfile.from_executor(executor, schema)
    except Exception:
        executor.close()
        raise
    return Pipeline(Generator(llm, schema), executor,
                    Validator(llm, schema, executor, profile=profile), threshold=threshold)


# ---------------------------------------------------------------------------
# session history
# ---------------------------------------------------------------------------
class HistoryStore:
    """In-memory, per-session history. Thread-safe; bounded in sessions and entries.

    The least recently used session is dropped past ``max_sessions``. History is lost on
    restart; swap in a persistent store with the same ``add``/``get`` methods if needed.
    """

    def __init__(self, max_sessions: int = 1000, max_entries: int = 200) -> None:
        self.max_sessions = max_sessions
        self.max_entries = max_entries
        self._data: OrderedDict[str, deque[dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, session_id: str, entry: dict[str, Any]) -> None:
        with self._lock:
            entries = self._data.pop(session_id, None) or deque(maxlen=self.max_entries)
            entries.append(entry)
            self._data[session_id] = entries
            while len(self._data) > self.max_sessions:
                self._data.popitem(last=False)

    def get(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        """Newest first."""
        with self._lock:
            entries = list(reversed(self._data.get(session_id, ())))
        return entries[:limit] if limit is not None else entries


def _history_entry(r: QueryResult) -> dict[str, Any]:
    return {"id": uuid.uuid4().hex, "timestamp": datetime.now(timezone.utc),
            "question": r.question, "status": r.status, "sql": r.sql,
            "confidence": r.confidence.overall if r.confidence else None,
            "row_count": r.result.row_count if r.result else None}


# ---------------------------------------------------------------------------
# app
# ---------------------------------------------------------------------------
DESCRIPTION = """Ask questions about the e-commerce database in plain English.

Each question goes through SQL generation, a SQL guardrail (read-only, row limit, no file
access), read-only execution, hallucination checks (back-translation, sanity checks, an
independently written second query, schema coverage) and a composite confidence score.
Pass the same `session_id` on every call to keep a history for that session."""


def default_pipeline() -> Pipeline:
    """Pipeline from the environment: ``LLM_PROVIDER`` + key, ``T2S_DB_PATH``, ``T2S_AUDIT_LOG``."""
    from dotenv import load_dotenv

    from app.llm import get_client

    load_dotenv()
    return build_pipeline(get_client(), os.environ.get("T2S_DB_PATH") or DEFAULT_DB_PATH,
                          audit_log=os.environ.get("T2S_AUDIT_LOG") or None)


def create_app(pipeline: Pipeline | None = None, *,
               history: HistoryStore | None = None) -> FastAPI:
    """Build the app. Without ``pipeline``, one is built from the environment at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = app.state.pipeline is None
        if owned:
            app.state.pipeline = default_pipeline()
        try:
            yield
        finally:
            if owned:
                app.state.pipeline.close()
                app.state.pipeline = None

    app = FastAPI(title="Text-to-SQL API", version=API_VERSION, description=DESCRIPTION,
                  lifespan=lifespan,
                  openapi_tags=[{"name": "query", "description": "Ask questions."},
                                {"name": "schema", "description": "What can be asked."},
                                {"name": "history", "description": "Per-session history."}])
    app.state.pipeline = pipeline
    app.state.history = history or HistoryStore()

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error on %s %s", request.method, request.url.path,
                         exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    def _pipeline(request: Request) -> Pipeline:
        p = request.app.state.pipeline
        if p is None:
            raise HTTPException(status_code=503, detail="Service is starting up")
        return p

    @app.post("/v1/query", response_model=QueryResult, tags=["query"],
              summary="Answer a question with SQL",
              responses={500: {"model": ErrorResponse}},
              description="Generates SQL, checks it, runs it read-only, validates it and "
                          "scores it. `status` tells you which fields are set: `ok` / "
                          "`low_confidence` (sql, result, confidence, validation, "
                          "guardrail warnings; `alternative` when a second query "
                          "disagreed), `clarification`, `unanswerable`, `blocked` (guardrail "
                          "violations or a refusal), `error` (a fixed message).")
    def query(body: QueryRequest, request: Request) -> QueryResult:
        session_id = (body.session_id or "").strip() or uuid.uuid4().hex
        if len(session_id) > MAX_SESSION_ID_LEN:
            raise HTTPException(status_code=422,
                                detail=f"session_id longer than {MAX_SESSION_ID_LEN} characters")
        result = _pipeline(request).answer(body.question)
        result.session_id = session_id
        request.app.state.history.add(session_id, _history_entry(result))
        return result

    @app.get("/v1/schema", response_model=SchemaResponse, tags=["schema"],
             summary="Tables, columns and glossary",
             description="The schema the generator sees: tables, typed columns, keys, "
                         "row counts, sample values for categorical columns, date ranges "
                         "and the business glossary.")
    def schema(request: Request) -> SchemaResponse:
        s = _pipeline(request).schema
        return SchemaResponse(tables=s.tables, glossary=s.glossary)

    @app.get("/v1/history", response_model=HistoryResponse, tags=["history"],
             summary="Past questions in a session", description="Newest first.")
    def history_(request: Request,
                 session_id: str = Query(..., min_length=1, max_length=MAX_SESSION_ID_LEN),
                 limit: int = Query(50, ge=1, le=200)) -> HistoryResponse:
        entries = request.app.state.history.get(session_id, limit)
        return HistoryResponse(session_id=session_id,
                               entries=[HistoryEntry(**e) for e in entries])

    from app.feedback import feedback_router  # M8: /v1/feedback, /v1/run
    app.include_router(feedback_router())

    return app


app = create_app()
