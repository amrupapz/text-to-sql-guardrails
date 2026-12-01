"""Shared contracts. Every milestone codes against these types.

Rule: do not change this file from a feature lane. If you need a change,
stop and report it so all lanes stay compatible.
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ---------- Generation (M4) ----------
class GeneratedSQL(BaseModel):
    sql: str
    explanation: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    tables: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)


class Interpretation(BaseModel):
    label: str                      # e.g. "Gross revenue"
    example_sql: str


class Clarification(BaseModel):
    """Returned instead of SQL when the question is ambiguous."""
    reason: str
    interpretations: list[Interpretation] = Field(min_length=2)


class Unanswerable(BaseModel):
    """Returned when the database cannot answer the question."""
    reason: str


# ---------- Guardrails (M2) ----------
class Violation(BaseModel):
    rule: str                       # e.g. "no_ddl", "row_limit", "max_subquery_depth"
    detail: str


class GuardrailResult(BaseModel):
    allowed: bool
    violations: list[Violation] = Field(default_factory=list)
    rewritten_sql: str | None = None    # e.g. with LIMIT injected
    warnings: list[str] = Field(default_factory=list)


# ---------- Execution (M5) ----------
class ExecutionResult(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool = False
    elapsed_ms: float
    explain_plan: str | None = None


# ---------- Validation / hallucination detection (M6) ----------
class SanityFlag(BaseModel):
    check: str                      # e.g. "null_heavy_column", "date_out_of_range"
    detail: str


class ValidationReport(BaseModel):
    syntax_valid: bool
    backtranslated_question: str | None = None
    backtranslation_score: float | None = Field(default=None, ge=0.0, le=1.0)
    sanity_flags: list[SanityFlag] = Field(default_factory=list)
    multiquery_agree: bool | None = None
    alt_sql: str | None = None
    schema_coverage: float | None = Field(default=None, ge=0.0, le=1.0)


# ---------- Confidence + API (M7) ----------
class ConfidenceBreakdown(BaseModel):
    syntax: float
    backtranslation: float
    sanity: float
    multiquery: float
    schema_coverage: float
    overall: float = Field(ge=0.0, le=1.0)


class QueryStatus(str, Enum):
    OK = "ok"
    BLOCKED = "blocked"
    CLARIFICATION = "clarification"
    UNANSWERABLE = "unanswerable"
    LOW_CONFIDENCE = "low_confidence"
    ERROR = "error"


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


class QueryResponse(BaseModel):
    status: QueryStatus
    question: str
    sql: str | None = None
    explanation: str | None = None
    result: ExecutionResult | None = None
    confidence: ConfidenceBreakdown | None = None
    validation: ValidationReport | None = None
    guardrail: GuardrailResult | None = None
    clarification: Clarification | None = None
    unanswerable: Unanswerable | None = None
    error: str | None = None


# ---------- Golden dataset (M3 / M9) ----------
class GoldenCase(BaseModel):
    id: str
    question: str
    category: str                   # lookup | join | aggregation | date | ambiguous | unanswerable | unsafe
    difficulty: str                 # easy | medium | hard
    sql: str | None = None          # verified SQL; None for ambiguous/unanswerable/unsafe
    expected_status: QueryStatus = QueryStatus.OK
    notes: str = ""
