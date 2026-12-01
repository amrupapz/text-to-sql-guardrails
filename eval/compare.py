"""Execution-match comparison for the M9 eval (no LLM calls).

    strict, lenient = compare(golden_rows, got_rows, ordered=..., percent=...)

Rules
-----
* Column names are ignored (aliases differ).
* **Numbers compare rounded to the golden precision.** Each golden column's precision is
  the largest number of decimals among its golden values (``Decimal('1111.30')`` -> 2,
  ``0.056`` -> 3, ``300`` -> 0), capped at ``MAX_DECIMALS`` so float summation noise in an
  unrounded golden value cannot decide a match. Both sides are rounded half-up to that
  precision before comparing. Numeric strings (DuckDB DECIMALs stored as text in
  golden.json) count as numbers.
* **Percentages are normalised.** When the case is about a rate/percentage (``percent``),
  a numeric generated column may also match after scaling by 100 or 1/100, so a fraction
  (0.0954) and a percentage (9.54) of the same quantity are equal. The scale is chosen
  per column, never per cell.
* Dates and timestamps compare as ISO strings; a midnight timestamp equals its date.
* Row order matters only when ``ordered`` is true.
* strict: same number of columns, golden column j is generated column j.
* lenient: the generated result may have extra columns, in any order: some one-to-one
  mapping of golden columns onto generated columns reproduces the golden rows.
  Both need the same number of rows.
"""
from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime
from datetime import time as dtime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

import sqlglot
from sqlglot import exp

MAX_DECIMALS = 6
MAX_COLUMN_MAPPINGS = 10_000
PERCENT_SCALES = (Decimal(1), Decimal(100), Decimal("0.01"))

_NUMERIC_STR = re.compile(r"^-?\d+(\.\d+)?$")
_PERCENT = re.compile(r"%|\b(percent|percentage|pct|rate|ratio|share|proportion|fraction)\b",
                      re.IGNORECASE)
_RANKING = re.compile(
    r"\b(rank(ed|ing)?|top|sort(ed)?|order(ed)? by|highest|lowest|most|least|best|worst|"
    r"cheapest|priciest|biggest|largest|smallest|first|last)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# what kind of comparison a case needs
# ---------------------------------------------------------------------------
def is_percent_case(question: str, golden_columns: Sequence[str] = ()) -> bool:
    """Does the question (or a golden column name) ask for a rate or percentage?"""
    text = question + " " + " ".join(c.replace("_", " ") for c in golden_columns)
    return bool(_PERCENT.search(text))


def has_top_level_order(sql: str) -> bool:
    try:
        tree = sqlglot.parse_one(sql, dialect="duckdb")
    except Exception:  # noqa: BLE001
        return False
    return isinstance(tree, exp.Query) and tree.args.get("order") is not None


def order_matters(question: str, golden_sql: str) -> bool:
    """Row order is checked only when the golden SQL sorts *and* the question asks for a
    ranking. A golden ``ORDER BY product_id`` that only makes the stored result stable
    does not make a differently sorted, otherwise identical answer wrong."""
    return has_top_level_order(golden_sql) and bool(_RANKING.search(question))


# ---------------------------------------------------------------------------
# value canonicalisation
# ---------------------------------------------------------------------------
def as_number(v: Any) -> Decimal | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return Decimal(repr(v))
    if isinstance(v, int):
        return Decimal(v)
    if isinstance(v, Decimal):
        return v if v.is_finite() else None
    if isinstance(v, str) and _NUMERIC_STR.match(v.strip()):
        try:
            return Decimal(v.strip())
        except InvalidOperation:
            return None
    return None


def decimals(d: Decimal) -> int:
    exponent = d.as_tuple().exponent
    if not isinstance(exponent, int):
        return 0
    return min(max(0, -exponent), MAX_DECIMALS)


def canon_other(v: Any) -> Any:
    if isinstance(v, bool):
        return ("bool", v)  # True must not equal 1
    if isinstance(v, datetime):
        return v.date().isoformat() if v.time() == dtime(0) and v.tzinfo is None \
            else v.isoformat()
    if isinstance(v, (date, dtime)):
        return v.isoformat()
    if isinstance(v, (list, tuple)):
        return tuple(canon_other(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, canon_other(x)) for k, x in v.items()))
    return v


class ColumnSpec:
    """How to canonicalise one golden column (and the generated column matched to it)."""

    def __init__(self, values: Sequence[Any], *, percent: bool) -> None:
        nums = [as_number(v) for v in values if v is not None]
        self.numeric = bool(nums) and all(n is not None for n in nums)
        self.places = max((decimals(n) for n in nums if n is not None), default=0) \
            if self.numeric else None
        self.scales = PERCENT_SCALES if (self.numeric and percent) else (Decimal(1),)

    def canon(self, v: Any, scale: Decimal = Decimal(1)) -> Any:
        if v is None:
            return None
        if self.numeric:
            n = as_number(v)
            if n is not None:
                q = (n * scale).quantize(Decimal(1).scaleb(-(self.places or 0)),
                                         rounding=ROUND_HALF_UP)
                return ("num", q + 0)  # + 0 turns -0 into 0
        return canon_other(v)


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------
def _same(a: list, b: list, ordered: bool) -> bool:
    return a == b if ordered else Counter(a) == Counter(b)


def compare(golden: Sequence[Sequence[Any]], got: Sequence[Sequence[Any]], *,
            ordered: bool, percent: bool = False) -> tuple[bool, bool]:
    """(strict, lenient) execution match of ``got`` against ``golden``."""
    if len(golden) != len(got):
        return False, False
    if not golden:
        return True, True
    n_exp, n_got = len(golden[0]), len(got[0])
    if n_got < n_exp:
        return False, False

    specs = [ColumnSpec([r[j] for r in golden], percent=percent) for j in range(n_exp)]
    gold_cols = [[specs[j].canon(r[j]) for r in golden] for j in range(n_exp)]
    gold_rows = [tuple(gold_cols[j][i] for j in range(n_exp)) for i in range(len(golden))]

    # (generated column, scale) pairs whose values alone already match golden column j
    candidates: list[list[tuple[int, Decimal]]] = []
    for j, spec in enumerate(specs):
        cand = [(k, s) for k in range(n_got) for s in spec.scales
                if _same([spec.canon(r[k], s) for r in got], gold_cols[j], ordered)]
        if not cand:
            return False, False
        candidates.append(cand)

    def rows_match(mapping: Sequence[tuple[int, Decimal]]) -> bool:
        projected = [tuple(specs[j].canon(r[k], s) for j, (k, s) in enumerate(mapping))
                     for r in got]
        return _same(projected, gold_rows, ordered)

    strict = False
    if n_got == n_exp:
        identity = [[c for c in candidates[j] if c[0] == j] for j in range(n_exp)]
        if all(identity):
            strict = any(rows_match(m) for m in
                         itertools.islice(itertools.product(*identity), MAX_COLUMN_MAPPINGS))
    if strict:
        return True, True
    for mapping in itertools.islice(itertools.product(*candidates), MAX_COLUMN_MAPPINGS):
        if len({k for k, _ in mapping}) == n_exp and rows_match(mapping):
            return False, True
    return False, False


def jsonable(v: Any) -> Any:
    """Plain-JSON form of a result value, for the results file."""
    if isinstance(v, Decimal):
        return str(v)
    if isinstance(v, (datetime, date, dtime)):
        return v.isoformat()
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return str(v)
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)
