"""M7: composite confidence score from the M6 ``ValidationReport``.

    breakdown = score(report)               # -> ConfidenceBreakdown
    if is_low(breakdown): ...               # overall < LOW_CONFIDENCE_THRESHOLD

Each signal is mapped to [0, 1], then combined as a weighted sum:

    overall = 0.10 * syntax
            + 0.25 * backtranslation
            + 0.20 * sanity
            + 0.30 * multiquery
            + 0.15 * schema_coverage

Signals
-------
* **syntax**: 1 if the SQL parsed, was one SELECT and the database accepted it, else 0.
* **backtranslation**: ``ValidationReport.backtranslation_score`` as is.
* **sanity**: ``1 - HARD_FLAG_PENALTY * hard - SOFT_FLAG_PENALTY * soft``, floored at 0.
  Soft flags are the ones ``validator.Thresholds.soft_checks`` treats as "reported but not
  suspicious alone" (``empty_result``); every other flag is hard.
* **multiquery**: 1 if an independently written query returned the same data, 0 if it
  returned different data.
* **schema_coverage**: ``ValidationReport.schema_coverage`` as is.

Missing evidence
----------------
``None`` in the report means the check could not run (the LLM call failed, the second
query failed or was identical, ...). That is no evidence either way, so
backtranslation and multiquery count as ``NEUTRAL`` (0.5): they neither raise nor sink
the score. ``schema_coverage`` is ``None`` only when the question names no table at
all, so nothing can be missing: it counts as 1.

Why these weights
-----------------
* multiquery (0.30): the strongest signal. It compares *executed results* of two
  queries written independently, so it catches wrong filters and joins that every
  text-based check misses.
* backtranslation (0.25): catches SQL that answers a different question (wrong
  aggregation, period, value), but it is an LLM paraphrase compared lexically, so it is
  noisier than an executed comparison.
* sanity (0.20): deterministic structural/result checks (cross joins, row explosion,
  out-of-range dates and aggregates). Precise when they fire, silent on most errors.
* schema_coverage (0.15): a missing table is a real signal, but the term map is coarse.
* syntax (0.10): by the time the score is computed the generator has already cleaned
  and checked the SQL and the executor has run it, so this is almost always 1 and adds
  little information on its own. It still acts as a hard gate (below).

Hard caps
---------
Two signals are decisive no matter how good the rest look:

* invalid syntax -> overall = 0;
* multiquery disagreement -> overall <= ``MULTIQUERY_DISAGREE_CAP`` (0.5), which is
  below ``LOW_CONFIDENCE_THRESHOLD`` (0.6), so a disagreement is always flagged.

With the defaults, a query with every check passing but no second-query evidence
scores 0.85. Without that evidence it drops below the threshold when, for example, one
hard sanity flag fires and the back-translation score is under 0.4.
"""
from __future__ import annotations

from collections.abc import Mapping

from app.contracts import ConfidenceBreakdown, ValidationReport
from app.validator import Thresholds

WEIGHTS: dict[str, float] = {
    "syntax": 0.10,
    "backtranslation": 0.25,
    "sanity": 0.20,
    "multiquery": 0.30,
    "schema_coverage": 0.15,
}
NEUTRAL = 0.5                       # value of a signal with no evidence
HARD_FLAG_PENALTY = 0.5             # per hard sanity flag
SOFT_FLAG_PENALTY = 0.1             # per soft sanity flag (e.g. empty_result)
MULTIQUERY_DISAGREE_CAP = 0.5
LOW_CONFIDENCE_THRESHOLD = 0.6
DEFAULT_THRESHOLDS = Thresholds()


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def sanity_signal(report: ValidationReport, thresholds: Thresholds = DEFAULT_THRESHOLDS) -> float:
    soft = sum(f.check in thresholds.soft_checks for f in report.sanity_flags)
    hard = len(report.sanity_flags) - soft
    return _clamp(1.0 - HARD_FLAG_PENALTY * hard - SOFT_FLAG_PENALTY * soft)


def score(
    report: ValidationReport,
    *,
    weights: Mapping[str, float] = WEIGHTS,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> ConfidenceBreakdown:
    """Combine the report's signals into a ``ConfidenceBreakdown`` (see module doc)."""
    signals = {
        "syntax": 1.0 if report.syntax_valid else 0.0,
        "backtranslation": (NEUTRAL if report.backtranslation_score is None
                            else _clamp(report.backtranslation_score)),
        "sanity": sanity_signal(report, thresholds),
        "multiquery": (NEUTRAL if report.multiquery_agree is None
                       else 1.0 if report.multiquery_agree else 0.0),
        "schema_coverage": (1.0 if report.schema_coverage is None
                            else _clamp(report.schema_coverage)),
    }
    total = sum(weights.values()) or 1.0
    overall = sum(weights.get(k, 0.0) * v for k, v in signals.items()) / total
    if not report.syntax_valid:
        overall = 0.0
    if report.multiquery_agree is False:
        overall = min(overall, MULTIQUERY_DISAGREE_CAP)
    return ConfidenceBreakdown(**signals, overall=round(_clamp(overall), 6))


def is_low(breakdown: ConfidenceBreakdown,
           threshold: float = LOW_CONFIDENCE_THRESHOLD) -> bool:
    return breakdown.overall < threshold


__all__ = [
    "DEFAULT_THRESHOLDS",
    "HARD_FLAG_PENALTY",
    "LOW_CONFIDENCE_THRESHOLD",
    "MULTIQUERY_DISAGREE_CAP",
    "NEUTRAL",
    "SOFT_FLAG_PENALTY",
    "WEIGHTS",
    "is_low",
    "sanity_signal",
    "score",
]
