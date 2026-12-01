"""M8: the feedback loop, which turns correct and incorrect answers into eval data.

* Thumbs-down (``record_incorrect``) appends a case to ``eval/feedback_cases.json``. Each
  case parses as ``GoldenCase`` (``category="feedback"``, ``sql=None`` until someone
  verifies a fix) and also keeps what was generated, so M9 can triage it. A case only
  moves to ``eval/golden.json`` after review. **This module never writes golden.json.**
* Thumbs-up (``record_correct``) adds a few-shot example to
  ``eval/few_shot_feedback.json``. ``load_feedback_few_shots`` reads that file (cached
  on mtime), and the generator adds those examples to its pool on every prompt, so a
  thumbs-up takes effect without a restart.

A thumbs-up is refused if the question or SQL matches a golden case: that would leak
eval answers into the prompt (``tests/test_generator.py`` enforces the same rule for the
built-in examples). The SQL must also pass ``clean_sql`` and the M2 guardrail.

Paths come from ``T2S_FEEDBACK_CASES`` / ``T2S_FEW_SHOT_FEEDBACK`` when set (tests use them).

``feedback_router()`` adds two endpoints to the M7 app:

* ``POST /v1/feedback``: record a verdict on an answer.
* ``POST /v1/run``: run SQL the user edited. It goes through the same guardrail, executor,
  validator and confidence scoring as ``/v1/query``. Only the generation step is skipped.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from sqlglot import exp

from app.contracts import GoldenCase, QueryStatus
from app.generator import FewShot, SQLCheckError, _parse, clean_sql
from app.guardrails import check_sql

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "eval" / "golden.json"
DEFAULT_CASES_PATH = ROOT / "eval" / "feedback_cases.json"
DEFAULT_FEW_SHOTS_PATH = ROOT / "eval" / "few_shot_feedback.json"

FEEDBACK_CATEGORY = "feedback"
FEEDBACK_DIFFICULTY = "unrated"
MAX_FEEDBACK_FEW_SHOTS = 200      # the oldest are dropped past this


class FeedbackError(ValueError):
    """The feedback cannot be recorded (bad SQL, golden leak, wrong target file)."""


def cases_path() -> Path:
    return Path(os.environ.get("T2S_FEEDBACK_CASES") or DEFAULT_CASES_PATH)


def few_shots_path() -> Path:
    return Path(os.environ.get("T2S_FEW_SHOT_FEEDBACK") or DEFAULT_FEW_SHOTS_PATH)


def _norm(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(";").strip()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# JSON list files
# ---------------------------------------------------------------------------
def _read_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text() or "[]")
    if not isinstance(data, list):
        raise FeedbackError(f"{path.name} must hold a JSON list")
    return data


def _write_list(path: Path, items: list[dict[str, Any]]) -> None:
    """Atomic: write a temp file next to ``path`` and rename it over."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _tables(sql: str) -> list[str]:
    """Base tables the query reads (CTE names excluded), in first-seen order."""
    tree = _parse(sql)
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    seen: dict[str, None] = {}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if name and name not in ctes:
            seen.setdefault(name, None)
    return list(seen)


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------
class FeedbackStore:
    """Appends thumbs-down cases and thumbs-up few-shots. Thread-safe within a process."""

    _lock = threading.Lock()

    def __init__(self, cases: str | Path | None = None, few_shots: str | Path | None = None,
                 *, golden: str | Path = GOLDEN_PATH) -> None:
        self.cases_path = Path(cases) if cases else cases_path()
        self.few_shots_path = Path(few_shots) if few_shots else few_shots_path()
        self.golden_path = Path(golden)
        for p in (self.cases_path, self.few_shots_path):
            if p.resolve() == self.golden_path.resolve() or p.name == GOLDEN_PATH.name:
                raise FeedbackError("feedback is never written to golden.json")

    # ---- golden leak check ----
    def _golden_match(self, question: str, sql: str | None) -> str | None:
        if not self.golden_path.exists():
            return None
        q, s = _norm(question), _norm(sql or "")
        for case in json.loads(self.golden_path.read_text()):
            if _norm(case.get("question", "")) == q or (s and _norm(case.get("sql") or "") == s):
                return case.get("id", "?")
        return None

    # ---- thumbs-down ----
    def record_incorrect(self, question: str, *, sql: str | None = None,
                         status: QueryStatus | str = QueryStatus.OK,
                         expected_status: QueryStatus | str = QueryStatus.OK,
                         comment: str = "", expected_sql: str | None = None,
                         confidence: float | None = None) -> tuple[dict[str, Any], bool]:
        """Append an eval case. Returns ``(case, created)``; the same question with the
        same generated SQL is stored once (``created=False`` the second time)."""
        question = question.strip()
        if not question:
            raise FeedbackError("question is empty")
        case = GoldenCase(
            id=f"fb_{uuid.uuid4().hex[:12]}", question=question,
            category=FEEDBACK_CATEGORY, difficulty=FEEDBACK_DIFFICULTY, sql=None,
            expected_status=QueryStatus(expected_status),
            notes=comment.strip() or "Marked incorrect in the UI; needs review.",
        ).model_dump(mode="json")
        case.update(source="ui_feedback", created_at=_now(), needs_review=True,
                    generated_sql=sql, generated_status=QueryStatus(status).value,
                    generated_confidence=confidence,
                    proposed_sql=(expected_sql or "").strip() or None)
        with self._lock:
            cases = _read_list(self.cases_path)
            key = (_norm(question), _norm(sql or ""))
            for old in cases:
                if (_norm(old.get("question", "")), _norm(old.get("generated_sql") or "")) == key:
                    return old, False
            cases.append(case)
            _write_list(self.cases_path, cases)
        return case, True

    # ---- thumbs-up ----
    def record_correct(self, question: str, sql: str, *,
                       explanation: str = "") -> tuple[dict[str, Any], bool]:
        """Add (or update) a few-shot SQL example. Returns ``(example, created)``."""
        question = question.strip()
        if not question:
            raise FeedbackError("question is empty")
        try:
            sql = clean_sql(sql or "")
        except SQLCheckError as e:
            raise FeedbackError(f"not a usable example: {e}") from e
        guard = check_sql(sql)
        if not guard.allowed:
            raise FeedbackError("the guardrail blocks this SQL: "
                                + ", ".join(v.rule for v in guard.violations))
        golden_id = self._golden_match(question, sql)
        if golden_id:
            raise FeedbackError(f"matches golden case {golden_id}; adding it as an example "
                                "would leak eval answers into the prompt")
        tables = _tables(sql)
        if not tables:
            raise FeedbackError("the SQL reads no table")
        example = {"id": f"fs_{uuid.uuid4().hex[:12]}", "question": question, "kind": "sql",
                   "sql": sql, "explanation": explanation.strip(), "tables": tables,
                   "source": "ui_feedback", "created_at": _now()}
        with self._lock:
            shots = _read_list(self.few_shots_path)
            for i, old in enumerate(shots):
                if _norm(old.get("question", "")) == _norm(question):
                    if _norm(old.get("sql", "")) == _norm(sql):
                        return old, False
                    example["id"] = old.get("id", example["id"])   # newer answer wins
                    shots[i] = example
                    break
            else:
                shots.append(example)
            _write_list(self.few_shots_path, shots[-MAX_FEEDBACK_FEW_SHOTS:])
        return example, True


# ---------------------------------------------------------------------------
# loader used by the generator
# ---------------------------------------------------------------------------
_cache: dict[str, tuple[tuple[int, int], tuple[FewShot, ...]]] = {}
_cache_lock = threading.Lock()


def _to_few_shot(item: dict[str, Any]) -> FewShot:
    sql = clean_sql(item["sql"])
    return FewShot(question=str(item["question"]).strip(), kind="sql",
                   tables=tuple(item.get("tables") or _tables(sql)), sql=sql,
                   explanation=str(item.get("explanation") or ""))


def load_feedback_few_shots(path: str | Path | None = None) -> tuple[FewShot, ...]:
    """Thumbs-up examples as ``FewShot``s. Missing or unreadable file -> ``()``; bad
    entries are skipped. Re-read only when the file changes."""
    p = Path(path) if path else few_shots_path()
    try:
        st = p.stat()
    except OSError:
        return ()
    stamp = (st.st_mtime_ns, st.st_size)
    with _cache_lock:
        hit = _cache.get(str(p))
        if hit and hit[0] == stamp:
            return hit[1]
    try:
        items = _read_list(p)
    except (ValueError, OSError):
        logger.warning("ignoring unreadable few-shot feedback file %s", p)
        items = []
    shots = []
    for item in items:
        try:
            shots.append(_to_few_shot(item))
        except (KeyError, TypeError, ValueError):
            logger.warning("skipping malformed few-shot feedback entry %r", item.get("id"))
    out = tuple(shots)
    with _cache_lock:
        _cache[str(p)] = (stamp, out)
    return out


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
class FeedbackRequest(BaseModel):
    verdict: Literal["correct", "incorrect"]
    question: str = Field(min_length=1, max_length=2000)
    sql: str | None = Field(default=None, max_length=20000)
    status: QueryStatus = QueryStatus.OK
    explanation: str | None = Field(default=None, max_length=4000)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    comment: str = Field(default="", max_length=4000)
    expected_sql: str | None = Field(default=None, max_length=20000,
                                     description="The user's fix, if any (stored unverified).")
    expected_status: QueryStatus = QueryStatus.OK


class FeedbackResponse(BaseModel):
    recorded: Literal["eval_case", "few_shot"]
    id: str
    created: bool = Field(description="False when an identical entry already existed.")


class RunRequest(BaseModel):
    sql: str = Field(min_length=1, max_length=20000)
    question: str = Field(default="(edited SQL)", min_length=1, max_length=2000)
    session_id: str | None = None


def feedback_router():
    """``/v1/feedback`` and ``/v1/run``. Built lazily: ``app.api`` imports this module."""
    from app import api

    router = APIRouter(prefix="/v1", tags=["feedback"])

    @router.post("/feedback", response_model=FeedbackResponse, summary="Mark an answer",
                 description="`incorrect` appends a case to eval/feedback_cases.json; "
                             "`correct` adds a few-shot example the generator uses.")
    def feedback(body: FeedbackRequest) -> FeedbackResponse:
        store = FeedbackStore()
        try:
            if body.verdict == "incorrect":
                item, created = store.record_incorrect(
                    body.question, sql=body.sql, status=body.status,
                    expected_status=body.expected_status, comment=body.comment,
                    expected_sql=body.expected_sql, confidence=body.confidence)
                return FeedbackResponse(recorded="eval_case", id=item["id"], created=created)
            if not body.sql:
                raise FeedbackError("a correct answer needs its SQL")
            item, created = store.record_correct(body.question, body.sql,
                                                 explanation=body.explanation or "")
            return FeedbackResponse(recorded="few_shot", id=item["id"], created=created)
        except FeedbackError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e

    @router.post("/run", response_model=api.QueryResult, tags=["query"],
                 summary="Run edited SQL",
                 description="Runs SQL the user edited through the same guardrail, "
                             "read-only executor, validator and confidence score as "
                             "/v1/query. Only generation is skipped.")
    def run(body: RunRequest, request: Request):
        session_id = (body.session_id or "").strip() or uuid.uuid4().hex
        if len(session_id) > api.MAX_SESSION_ID_LEN:
            raise HTTPException(status_code=422, detail="session_id too long")
        pipeline = request.app.state.pipeline
        if pipeline is None:
            raise HTTPException(status_code=503, detail="Service is starting up")
        result = run_user_sql(pipeline, body.question, body.sql)
        result.session_id = session_id
        request.app.state.history.add(session_id, api._history_entry(result))
        return result

    return router


def run_user_sql(pipeline: Any, question: str, sql: str) -> Any:
    """The post-generation half of ``Pipeline.answer``, for SQL the user edited.

    Returns an ``app.api.QueryResult``. The guardrail always runs first (inside
    ``Executor.run``); blocked SQL is never executed."""
    from app import api
    from app.confidence import is_low, score
    from app.validator import suspicion_reasons

    base: dict[str, Any] = {"question": question, "sql": sql,
                            "explanation": "Edited by the user."}
    run = pipeline.executor.run(sql, question=question)
    guard = api._public_guardrail(run.guardrail)
    if not run.guardrail.allowed:
        if all(api._scan_failed(v) for v in run.guardrail.violations):
            return api.QueryResult(status=QueryStatus.ERROR, error=api.MSG_DB_REJECTED,
                                   guardrail=guard, **base)
        return api.QueryResult(status=QueryStatus.BLOCKED, guardrail=guard, **base)
    if run.result is None:
        logger.warning("edited SQL failed: %s", run.error)
        msg = api.MSG_TIMEOUT if "timeout" in (run.error or "").lower() else api.MSG_DB_REJECTED
        return api.QueryResult(status=QueryStatus.ERROR, error=msg, guardrail=guard, **base)
    try:
        outcome = pipeline.validator.validate_detailed(question, sql, run.result)
    except Exception:
        logger.exception("validation failed for edited SQL")
        return api.QueryResult(status=QueryStatus.LOW_CONFIDENCE, result=run.result,
                               guardrail=guard, reasons=[api.MSG_VALIDATION_FAILED], **base)
    report = outcome.report
    confidence = score(report, thresholds=pipeline.thresholds)
    alternative = None
    if report.multiquery_agree is False and outcome.alt_result is not None and report.alt_sql:
        alternative = api.AlternativeResult(sql=report.alt_sql, result=outcome.alt_result,
                                            divergence=outcome.divergence)
    status = QueryStatus.LOW_CONFIDENCE if is_low(confidence, pipeline.threshold) \
        else QueryStatus.OK
    return api.QueryResult(status=status, result=run.result, confidence=confidence,
                           validation=report, guardrail=guard, alternative=alternative,
                           reasons=suspicion_reasons(report, pipeline.thresholds), **base)


__all__ = ["FeedbackError", "FeedbackStore", "feedback_router", "load_feedback_few_shots",
           "run_user_sql"]
