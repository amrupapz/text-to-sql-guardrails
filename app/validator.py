"""M6: hallucination detection for generated SQL.

    v = Validator(llm, schema, executor)
    report = v.validate("How many web orders in 2024?", sql)        # -> ValidationReport
    reasons = suspicion_reasons(report)                             # [] = nothing suspicious

Four independent signals, all reported in the contract's ``ValidationReport``:

1. **Back-translation** (``backtranslated_question``, ``backtranslation_score``). The LLM
   sees only the schema and the SQL (never the user's question) and says what question the
   SQL answers. A second LLM call, the judge (``JUDGE_RULES``, ``SameQuestion``), sees the
   original question and the back-translation and answers whether they ask for the same
   thing: ``same`` scores 1.0, ``minor_difference`` 0.75, ``different`` 0.0
   (``JUDGE_SCORES``). It ignores wording, how dates are spelled and reasonable readings
   of vague terms, which a lexical comparison cannot.

   If the judge call fails, the offline heuristic ``backtranslation_score`` is used:

       score = sqrt(lexical) * tables * aggregation * period * values

   * lexical: cosine similarity of the two texts (bag of words with light stemming and
     synonyms, or an injected ``Embedder``). The square root keeps paraphrases that share
     few words from being punished too much.
   * tables: share of the tables the question talks about that the back-translation
     also talks about (term map + sample values, see ``TermIndex``).
   * aggregation: share of the question's aggregation intents (avg, min, max, and
     count/sum as one "total" class) that the back-translation keeps; 0 if it adds a
     conflicting one (avg vs total, min vs max).
   * period: overlap (intersection over union, in days) of the dates both texts name.
   * values: share of the question's categorical values ('web', 'Canada', ...) kept.

   A factor is left out (counts as 1) when the question gives it nothing to check.

2. **Result sanity checks** (``sanity_flags``). Structural checks on the SQL plus checks on
   the result, against a ``DataProfile`` (row counts, numeric ranges, date spans):
   ``missing_join_condition``, ``join_not_on_foreign_key``, ``row_explosion``,
   ``aggregate_out_of_range``, ``null_heavy_column``, ``empty_result``,
   ``date_out_of_range``, ``date_range_mismatch``, ``date_filter_missing``,
   ``aggregation_mismatch``, ``unknown_table``, ``unknown_column``.

3. **Multi-query validation** (``multiquery_agree``, ``alt_sql``). A second LLM call writes
   its own SQL for the question without seeing the first SQL. Both run; results are
   compared ignoring column order/names and numeric type; when one result is the first
   rows of the other, in the same order, they agree and the divergence note records the
   minor difference. That needs the shorter side to have been cut off by its own LIMIT,
   or the primary to be ordered (ORDER BY) with the alternative the shorter one, however
   it picked its rows (LIMIT, a MAX() subquery, ROW_NUMBER()). Otherwise a matching first
   row is a coincidence and counts as disagreement. ``None`` means no independent
   evidence (no executor, the alternative failed, or it is the same SQL).
   ``validate_detailed`` also returns both result sets and a divergence note, so a caller
   can show both.

4. **Schema coverage** (``schema_coverage``). Share of the tables the question refers to
   that the SQL reads, either directly or as the FK parent of a table or column it reads
   (``orders.customer_id`` covers ``customers``; reading ``order_items`` covers ``orders``).
   ``None`` when the question names no table.

``suspicion_reasons`` turns a report into a list of human-readable reasons using
``Thresholds`` (``empty_result`` is a soft flag: reported, but not suspicious alone).
M7 turns the same fields into a confidence score.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.contracts import ExecutionResult, GeneratedSQL, SanityFlag, ValidationReport
from app.generator import DIALECT, Embedder, SQLCheckError, clean_sql
from app.guardrails import SCAN_ESTIMATE
from app.llm import LLMClient
from app.schema import Schema

if TYPE_CHECKING:
    from app.executor import Executor, RunOutcome

Interval = tuple["date | None", "date | None"]   # [lo, hi), either side open


# ---------------------------------------------------------------------------
# thresholds
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Thresholds:
    backtranslation: float = 0.5        # flag below this score
    coverage: float = 1.0               # flag below this coverage
    null_fraction: float = 0.5          # a column this NULL-heavy is flagged...
    null_min_rows: int = 3              # ...if the result has at least this many rows
    # Reported in sanity_flags, but not suspicious on their own: an empty answer is often
    # the right answer ("which customers never ordered?").
    soft_checks: frozenset[str] = frozenset({"empty_result"})


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset((
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for", "from", "how",
    "i", "in", "is", "it", "many", "me", "much", "of", "on", "or", "our", "per", "show", "the",
    "to", "was", "we", "what", "when", "where", "which", "who", "whose", "with", "there", "have",
    "has", "had", "all", "any", "were", "been", "this", "that", "those", "these", "its", "their",
    "they", "you", "your", "us", "can", "please", "give", "list", "tell", "up", "via", "into",
    "each", "get", "got", "r", "u", "pls", "gimme", "whats", "s", "t", "d", "ll", "will", "would",
    "could", "should", "than", "then",
))
_SYNONYMS = {"mean": "average", "avg": "average", "highest": "max", "maximum": "max",
             "largest": "max", "biggest": "max", "lowest": "min", "smallest": "min",
             "minimum": "min", "client": "customer", "acct": "account", "ppl": "people",
             "sum": "total", "purchase": "order", "bought": "ordered", "sold": "sale"}


def _tokens(text: str) -> list[str]:
    out = []
    for w in _WORD.findall(text.lower().replace("_", " ")):
        if w in _STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(_SYNONYMS.get(w, w))
    return out


def _bag_cosine(a: str, b: str) -> float:
    ca, cb = Counter(_tokens(a)), Counter(_tokens(b))
    dot = sum(ca[w] * cb[w] for w in ca)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na and nb else 0.0


def _embed_cosine(a: str, b: str, embedder: Embedder) -> float:
    va, vb = embedder.embed([a, b])
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    return dot / (na * nb) if na and nb else 0.0


# ---------- aggregation intent ----------
_INTENTS: dict[str, re.Pattern[str]] = {
    "avg": re.compile(r"\b(average|avg|mean)\b"),
    "max": re.compile(r"\b(highest|largest|biggest|maximum|max|latest|top)\b|(?<!at )\bmost\b"),
    "min": re.compile(r"\b(lowest|smallest|cheapest|minimum|min|earliest|fewest)\b"
                      r"|(?<!at )\bleast\b"),
    "count": re.compile(r"\bhow many\b|\bnumber of\b|\bcounts?\b"),
    "sum": re.compile(r"\b(sum|revenue|how much)\b"),
}
# "total <noun>" asks for a sum unless the text also asks for avg/min/max, where it is
# just the thing being aggregated ("average total amount", "highest total value").
_WEAK_SUM = re.compile(r"\btotal (revenue|sales|amount|value|quantity|number|cost|profit|units)\b")
_CONFLICTS = {"avg": {"total"}, "total": {"avg"}, "min": {"max"}, "max": {"min"}}


def _intent_classes(intents: set[str]) -> set[str]:
    """Count and sum are both totals ("how many units" is SUM(quantity))."""
    return {"total" if i in ("count", "sum") else i for i in intents}


def aggregation_intents(text: str) -> set[str]:
    """Which aggregations a question asks for: subset of {avg, max, min, count, sum}."""
    low = text.lower()
    found = {name for name, rx in _INTENTS.items() if rx.search(low)}
    if _WEAK_SUM.search(low) and not found & {"avg", "min", "max"}:
        found.add("sum")
    return found


# ---------- dates in questions ----------
_MONTHS = {m: i for i, names in enumerate(
    [("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
     ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"),
     ("october", "oct"), ("november", "nov"), ("december", "dec")], start=1) for m in names}
_MON = "(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_YR = r"((?:19|20)\d{2}|'\d{2})"
_ORD = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
_ORD_RX = "(" + "|".join(_ORD) + ")"
_RELATIVE = re.compile(r"\b(since|before|after|until|till|last|past|previous|next|ago|"
                       r"this (year|month|quarter|week)|ytd|to date)\b")


def _year(tok: str) -> int:
    return 2000 + int(tok[1:]) if tok.startswith("'") else int(tok)


def _add_months(d: date, n: int) -> date:
    m = d.month - 1 + n
    return date(d.year + m // 12, m % 12 + 1, 1)


def _month_iv(y: int, m: int, months: int = 1) -> Interval:
    start = date(y, m, 1)
    return start, _add_months(start, months)


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _day_iv(d: date | None) -> Interval | None:
    return (d, d + timedelta(days=1)) if d else None


def _year_iv(y: int) -> Interval:
    return date(y, 1, 1), date(y + 1, 1, 1)


def _range_iv(m1: str, d1: str | None, y1: str | None, m2: str, d2: str | None,
              y2: str) -> Interval | None:
    end_y = _year(y2)
    start_y = _year(y1) if y1 else end_y
    lo = _safe_date(start_y, _MONTHS[m1], int(d1) if d1 else 1)
    if d2:
        last = _safe_date(end_y, _MONTHS[m2], int(d2))
        hi = last + timedelta(days=1) if last else None
    else:
        hi = _add_months(date(end_y, _MONTHS[m2], 1), 1)
    return (lo, hi) if lo and hi and lo < hi else None


_PERIOD_PATTERNS: list[tuple[re.Pattern[str], Any]] = [
    (re.compile(rf"\b(?:between|from)\s+{_MON}(?:\s+(\d{{1,2}})(?:st|nd|rd|th)?)?,?(?:\s+{_YR})?"
                rf"\s+(?:and|to|through|thru|-)\s+{_MON}(?:\s+(\d{{1,2}})(?:st|nd|rd|th)?)?,?"
                rf"\s+{_YR}"),
     lambda g: _range_iv(*g)),
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"),
     lambda g: _day_iv(_safe_date(int(g[0]), int(g[1]), int(g[2])))),
    (re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+{_YR}"),
     lambda g: _day_iv(_safe_date(_year(g[2]), _MONTHS[g[0]], int(g[1])))),
    (re.compile(rf"\b{_MON},?\s+(?:of\s+)?{_YR}"),
     lambda g: _month_iv(_year(g[1]), _MONTHS[g[0]])),
    (re.compile(rf"\bq([1-4])\s*(?:of\s+)?{_YR}"),
     lambda g: _month_iv(_year(g[1]), (int(g[0]) - 1) * 3 + 1, 3)),
    (re.compile(rf"\b{_ORD_RX}\s+quarter\s+(?:of\s+)?{_YR}"),
     lambda g: _month_iv(_year(g[1]), (_ORD[g[0]] - 1) * 3 + 1, 3)),
    (re.compile(rf"\bh([12])\s*(?:of\s+)?{_YR}"),
     lambda g: _month_iv(_year(g[1]), 1 if g[0] == "1" else 7, 6)),
    (re.compile(rf"\b(first|second|1st|2nd)\s+half\s+(?:of\s+)?{_YR}"),
     lambda g: _month_iv(_year(g[1]), 1 if _ORD[g[0]] == 1 else 7, 6)),
    (re.compile(r"(?<![\w'$-])((?:19|20)\d{2})(?![\w-])|(?<![\w])('\d{2})\b"),
     lambda g: _year_iv(_year(g[0] or g[1]))),
]


def question_periods(text: str) -> list[Interval]:
    """Calendar periods named in ``text``, as sorted unique [lo, hi) date intervals.

    Understands years ('24 too), months, quarters (Q2, second quarter), halves (H1, first
    half), ISO dates, "June 15, 2025" and "between <date> and <date>".
    """
    low = text.lower()
    found: set[Interval] = set()
    for rx, make in _PERIOD_PATTERNS:
        for m in list(rx.finditer(low)):
            iv = make(m.groups())
            if iv:
                found.add(iv)
            low = low[:m.start()] + " " * (m.end() - m.start()) + low[m.end():]
    return sorted(found)


def _iv_days(iv: Interval) -> int:
    lo, hi = iv
    return max((hi - lo).days, 0) if lo and hi else 0


def _period_overlap(a: list[Interval], b: list[Interval]) -> float:
    """Intersection over union (in days) of two sets of closed intervals."""
    def days(ivs: list[Interval]) -> set[date]:
        out: set[date] = set()
        for lo, hi in ivs:
            if lo and hi:
                out.update(lo + timedelta(days=i) for i in range((hi - lo).days))
        return out
    da, db = days(a), days(b)
    return len(da & db) / len(da | db) if da | db else 1.0


# ---------------------------------------------------------------------------
# question -> tables
# ---------------------------------------------------------------------------
#: Words (after ``_tokens`` stemming) that point to a table in the seeded e-commerce
#: schema. Tables that are not in the schema are ignored, so this is safe on others.
DEFAULT_TABLE_TERMS: dict[str, tuple[str, ...]] = {
    **{w: ("customers",) for w in (
        "customer", "client", "buyer", "shopper", "account", "acct", "people", "ppl",
        "signup", "signed", "email", "city", "citie", "country", "countrie")},
    **{w: ("orders",) for w in ("order", "ordered", "purchase", "purchased", "bought",
                                "revenue", "sale", "aov")},
    **{w: ("order_items",) for w in ("line", "unit", "quantity", "discount", "discounted",
                                     "sold")},
    **{w: ("products",) for w in ("product", "price", "catalog", "discontinued")},
    **{w: ("categories",) for w in ("category", "categorie")},
    "profit": ("order_items", "products"),
}


def _raw_stems(text: str) -> list[str]:
    """Stemmed tokens without synonym mapping (``sold`` must stay ``sold`` here)."""
    out = []
    for w in _WORD.findall(text.lower().replace("_", " ")):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


class TermIndex:
    """Finds the tables and categorical values a piece of text talks about."""

    def __init__(self, schema: Schema | None = None,
                 table_terms: Mapping[str, Sequence[str]] = DEFAULT_TABLE_TERMS) -> None:
        names = set(schema.table_names()) if schema is not None else None
        self.terms: dict[str, set[str]] = {}
        for word, tables in table_terms.items():
            keep = {t for t in tables if names is None or t in names}
            if keep:
                self.terms.setdefault(word, set()).update(keep)
        self.values: list[tuple[str, re.Pattern[str], str]] = []
        if schema is None:
            return
        for t in schema.tables:
            stems = _raw_stems(t.name)
            if len(stems) == 1:
                self.terms.setdefault(stems[0], set()).add(t.name)
            for c in t.columns:
                for v in c.sample_values:
                    low = v.lower()
                    if len(low) >= 2:
                        rx = re.compile(r"(?<![\w])" + re.escape(low) + r"(?![\w])")
                        self.values.append((low, rx, t.name))

    def tables(self, text: str) -> set[str]:
        out: set[str] = set()
        for w in _raw_stems(text):
            out |= self.terms.get(w, set())
        low = text.lower()
        out |= {table for _, rx, table in self.values if rx.search(low)}
        return out

    def mentioned_values(self, text: str) -> set[str]:
        low = text.lower()
        return {v for v, rx, _ in self.values if rx.search(low)}


_DEFAULT_TERMS = TermIndex()


def backtranslation_score(question: str, backtranslated: str, *,
                          embedder: Embedder | None = None,
                          terms: TermIndex | None = None) -> float:
    """How well the back-translated question matches the original, in [0, 1]."""
    terms = terms or _DEFAULT_TERMS
    lexical = (_embed_cosine(question, backtranslated, embedder) if embedder
               else _bag_cosine(question, backtranslated))
    score = math.sqrt(max(min(lexical, 1.0), 0.0))

    qt, bt = terms.tables(question), terms.tables(backtranslated)
    if qt:
        score *= len(qt & bt) / len(qt)

    qi = _intent_classes(aggregation_intents(question))
    bi = _intent_classes(aggregation_intents(backtranslated))
    if qi:
        if any(_CONFLICTS.get(i, set()) & (bi - qi) for i in qi):
            score = 0.0
        else:
            score *= len(qi & bi) / len(qi)

    qp, bp = question_periods(question), question_periods(backtranslated)
    if qp:
        score *= _period_overlap(qp, bp) if bp else 0.5

    qv = terms.mentioned_values(question)
    if qv:
        score *= len(qv & terms.mentioned_values(backtranslated)) / len(qv)
    return max(0.0, min(1.0, score))


# ---------------------------------------------------------------------------
# data profile
# ---------------------------------------------------------------------------
_NUMERIC = ("TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT", "HUGEINT", "UTINYINT",
            "USMALLINT", "UINTEGER", "UBIGINT", "DECIMAL", "NUMERIC", "DOUBLE", "FLOAT",
            "REAL")
_DATE = ("DATE", "TIMESTAMP")


def _is_numeric(typ: str) -> bool:
    return typ.upper().startswith(_NUMERIC)


def _is_date(typ: str) -> bool:
    return typ.upper().startswith(_DATE)


def _as_date(v: Any) -> date | None:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return None


@dataclass
class DataProfile:
    """What "plausible" means for this database: sizes, numeric ranges, date spans."""

    row_counts: dict[str, int] = field(default_factory=dict)
    numeric: dict[str, tuple[float, float, float]] = field(default_factory=dict)  # min,max,sum|x|
    dates: dict[str, tuple[date, date]] = field(default_factory=dict)            # min,max

    @classmethod
    def from_schema(cls, schema: Schema) -> DataProfile:
        return cls(row_counts={t.name: t.row_count for t in schema.tables})

    @classmethod
    def from_executor(cls, executor: Executor, schema: Schema) -> DataProfile:
        """One aggregate query per table, run through the guarded executor."""
        prof = cls.from_schema(schema)
        for t in schema.tables:
            parts = ["COUNT(*)"]
            cols: list[tuple[str, str]] = []
            for c in t.columns:
                q = '"' + c.name.replace('"', '""') + '"'
                if _is_numeric(c.type):
                    parts += [f"MIN({q})", f"MAX({q})", f"SUM(ABS({q}))"]
                    cols.append((c.name, "num"))
                elif _is_date(c.type):
                    parts += [f"MIN({q})", f"MAX({q})"]
                    cols.append((c.name, "date"))
            table = '"' + t.name.replace('"', '""') + '"'
            out = executor.run(f"SELECT {', '.join(parts)} FROM {table}")
            if out.result is None or not out.result.rows:
                continue
            row = list(out.result.rows[0])
            prof.row_counts[t.name] = int(row.pop(0))
            for name, kind in cols:
                if kind == "num":
                    lo, hi, tot = row[:3]
                    del row[:3]
                    if lo is not None:
                        prof.numeric[f"{t.name}.{name}"] = (float(lo), float(hi), float(tot))
                else:
                    lo, hi = row[:2]
                    del row[:2]
                    if lo is not None:
                        prof.dates[f"{t.name}.{name}"] = (_as_date(lo), _as_date(hi))
        return prof

    def date_span(self, column: str) -> tuple[date, date] | None:
        """Span for ``table.column`` or a bare column name (first match)."""
        if column in self.dates:
            return self.dates[column]
        for key, span in self.dates.items():
            if key.split(".", 1)[1] == column:
                return span
        return None

    def overall_date_span(self) -> tuple[date, date] | None:
        if not self.dates:
            return None
        return min(s[0] for s in self.dates.values()), max(s[1] for s in self.dates.values())


# ---------------------------------------------------------------------------
# SQL helpers
# ---------------------------------------------------------------------------
def _parse(sql: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, dialect=DIALECT)
    except (SqlglotError, ValueError):
        return None


def _from(sel: exp.Select) -> exp.Expression | None:
    return sel.args.get("from_") or sel.args.get("from")


def _conjuncts(e: exp.Expression | None) -> Iterable[exp.Expression]:
    if e is None:
        return
    if isinstance(e, exp.Where):
        yield from _conjuncts(e.this)
    elif isinstance(e, exp.And):
        yield from _conjuncts(e.this)
        yield from _conjuncts(e.expression)
    elif isinstance(e, exp.Paren):
        yield from _conjuncts(e.this)
    else:
        yield e


def _cte_names(tree: exp.Expression) -> set[str]:
    return {c.alias_or_name for c in tree.find_all(exp.CTE)}


def _sources(sel: exp.Select) -> list[exp.Expression]:
    out = []
    frm = _from(sel)
    if frm is not None and frm.this is not None:
        out.append(frm.this)
    out += [j.this for j in sel.args.get("joins") or [] if j.this is not None]
    return out


def _single_row_subquery(node: exp.Expression) -> bool:
    inner = node.this if isinstance(node, exp.Subquery) else None
    return (isinstance(inner, exp.Select) and not inner.args.get("group")
            and any(isinstance(e.unalias(), exp.AggFunc) for e in inner.expressions))


def _alias_map(tree: exp.Expression, schema: Schema) -> dict[str, str]:
    """alias -> schema table name, for every base table in the tree."""
    known = set(schema.table_names())
    ctes = _cte_names(tree)
    out: dict[str, str] = {}
    for t in tree.find_all(exp.Table):
        if t.name in known and t.name not in ctes:
            out[t.alias_or_name] = t.name
            out.setdefault(t.name, t.name)
    return out


def _used(tree: exp.Expression, schema: Schema) -> tuple[set[str], set[tuple[str, str]]]:
    """(tables, (table, column)) the query reads. Unqualified columns are attributed when
    exactly one query table has them."""
    aliases = _alias_map(tree, schema)
    tables = set(aliases.values())
    cols_of = {t.name: {c.name for c in t.columns} for t in schema.tables}
    cols: set[tuple[str, str]] = set()
    for c in tree.find_all(exp.Column):
        if not c.name:
            continue
        if c.table:
            if c.table in aliases:
                cols.add((aliases[c.table], c.name))
            continue
        owners = [t for t in tables if c.name in cols_of.get(t, set())]
        if len(owners) == 1:
            cols.add((owners[0], c.name))
    return tables, cols


# ---------- date filters in SQL ----------
_PART_FUNCS = {"Year": "year", "Month": "month", "Quarter": "quarter", "Day": "day"}


def _literal_date(node: exp.Expression) -> date | None:
    while isinstance(node, (exp.Cast, exp.TryCast, exp.Paren)):
        node = node.this
    if isinstance(node, exp.Literal) and node.is_string:
        try:
            return date.fromisoformat(node.this[:10])
        except ValueError:
            return None
    return None


def _literal_int(node: exp.Expression) -> int | None:
    while isinstance(node, (exp.Cast, exp.Paren)):
        node = node.this
    if isinstance(node, exp.Literal) and re.fullmatch(r"\d+", str(node.this)):
        return int(node.this)
    return None


def _date_target(node: exp.Expression, date_cols: set[str]) -> tuple[str, str] | None:
    """(column, part) if ``node`` is a date column or a date part of one."""
    while isinstance(node, (exp.Cast, exp.TryCast, exp.Paren)):
        node = node.this

    def col(n: exp.Expression | None) -> str | None:
        while isinstance(n, (exp.Cast, exp.TryCast)):
            n = n.this
        return n.name if isinstance(n, exp.Column) and n.name in date_cols else None

    if isinstance(node, exp.Column):
        return (node.name, "date") if node.name in date_cols else None
    name = type(node).__name__
    if name in _PART_FUNCS and (c := col(node.this)):
        return c, _PART_FUNCS[name]
    if isinstance(node, exp.Extract) and (c := col(node.expression)):
        return c, node.this.name.lower()
    if isinstance(node, exp.Anonymous) and node.name.lower() in ("date_part", "datepart",
                                                                  "quarter", "year", "month"):
        args = node.expressions
        if node.name.lower() in ("quarter", "year", "month") and args and (c := col(args[0])):
            return c, node.name.lower()
        if len(args) == 2 and isinstance(args[0], exp.Literal) and (c := col(args[1])):
            return c, args[0].name.lower()
    if isinstance(node, exp.TimeToStr) and (c := col(node.this)):
        fmt = node.args.get("format")
        fmt = fmt.name if fmt is not None else ""
        if fmt == "%Y":
            return c, "year"
        if fmt == "%Y-%m":
            return c, "ym"
    if isinstance(node, (exp.TimestampTrunc, exp.DateTrunc)) and (c := col(node.this)):
        unit = node.args.get("unit")
        return c, "trunc:" + (unit.name.lower() if unit is not None else "")
    return None


_FLIP = {exp.GT: exp.LT, exp.LT: exp.GT, exp.GTE: exp.LTE, exp.LTE: exp.GTE, exp.EQ: exp.EQ}


@dataclass
class _Acc:
    lo: date | None = None
    hi: date | None = None
    years: list[int | None] = field(default_factory=lambda: [None, None])
    months: list[int | None] = field(default_factory=lambda: [None, None])

    def bound(self, lo: date | None = None, hi: date | None = None) -> None:
        if lo is not None:
            self.lo = lo if self.lo is None else max(self.lo, lo)
        if hi is not None:
            self.hi = hi if self.hi is None else min(self.hi, hi)

    @staticmethod
    def _range(r: list[int | None], lo: int | None, hi: int | None) -> None:
        if lo is not None:
            r[0] = lo if r[0] is None else max(r[0], lo)
        if hi is not None:
            r[1] = hi if r[1] is None else min(r[1], hi)

    def interval(self) -> Interval:
        lo, hi = self.lo, self.hi
        ylo, yhi = self.years
        y_lo = date(ylo, 1, 1) if ylo else None
        y_hi = date(yhi + 1, 1, 1) if yhi else None
        if ylo and ylo == yhi and self.months != [None, None]:
            m1, m2 = self.months[0] or 1, self.months[1] or 12
            y_lo, y_hi = date(ylo, m1, 1), _add_months(date(ylo, m2, 1), 1)
        if y_lo:
            lo = y_lo if lo is None else max(lo, y_lo)
        if y_hi:
            hi = y_hi if hi is None else min(hi, y_hi)
        return lo, hi


def _apply_cmp(acc: _Acc, part: str, op: type, value: exp.Expression) -> None:
    if part == "date":
        d = _literal_date(value)
        if d is None:
            return
        nxt = d + timedelta(days=1)
        acc.bound(**{exp.GTE: {"lo": d}, exp.GT: {"lo": nxt}, exp.LT: {"hi": d},
                     exp.LTE: {"hi": nxt}, exp.EQ: {"lo": d, "hi": nxt}}[op])
    elif part.startswith("trunc:"):
        d = _literal_date(value)
        unit = part.split(":", 1)[1]
        months = {"month": 1, "quarter": 3, "year": 12}.get(unit)
        if d is None:
            return
        if op is exp.EQ and months:
            acc.bound(d, _add_months(d, months))
        elif op is exp.EQ and unit == "day":
            acc.bound(d, d + timedelta(days=1))
        elif op is exp.GTE:
            acc.bound(lo=d)
        elif op is exp.LT:
            acc.bound(hi=d)
    elif part == "ym":
        m = re.fullmatch(r"(\d{4})-(\d{2})", value.name if isinstance(value, exp.Literal) else "")
        if m and op is exp.EQ:
            acc.bound(*_month_iv(int(m[1]), int(m[2])))
    elif part in ("year", "month", "quarter"):
        n = _literal_int(value) if not (isinstance(value, exp.Literal) and value.is_string) \
            else (int(value.name) if value.name.isdigit() else None)
        if n is None:
            return
        lo, hi = {exp.EQ: (n, n), exp.GTE: (n, None), exp.GT: (n + 1, None),
                  exp.LTE: (None, n), exp.LT: (None, n - 1)}[op]
        if part == "year":
            _Acc._range(acc.years, lo, hi)
        elif part == "month":
            _Acc._range(acc.months, lo, hi)
        else:
            _Acc._range(acc.months, (lo - 1) * 3 + 1 if lo else None, hi * 3 if hi else None)


def _date_columns(schema: Schema) -> set[str]:
    return {c.name for t in schema.tables for c in t.columns if _is_date(c.type)}


def sql_date_intervals(sql: str | exp.Expression, schema: Schema) -> dict[str, Interval]:
    """Date range each date column is restricted to by AND-ed filters, as [lo, hi).

    Reads WHERE and JOIN ON clauses of every SELECT (subqueries included). Handles
    comparisons/BETWEEN on the column, year()/month()/quarter()/EXTRACT/date_part,
    strftime('%Y'), and date_trunc(...) = date. Filters under OR are ignored.
    """
    tree = _parse(sql) if isinstance(sql, str) else sql
    if tree is None:
        return {}
    date_cols = _date_columns(schema)
    acc: dict[str, _Acc] = {}
    for sel in tree.find_all(exp.Select):
        conds = [sel.args.get("where")] + [j.args.get("on") for j in sel.args.get("joins") or []]
        for cond in conds:
            for p in _conjuncts(cond):
                if isinstance(p, exp.Between):
                    t = _date_target(p.this, date_cols)
                    if t:
                        a = acc.setdefault(t[0], _Acc())
                        _apply_cmp(a, t[1], exp.GTE, p.args["low"])
                        _apply_cmp(a, t[1], exp.LTE, p.args["high"])
                elif type(p) in _FLIP:
                    op, left, right = type(p), p.this, p.expression
                    t = _date_target(left, date_cols)
                    if t is None:
                        t, op, right = _date_target(right, date_cols), _FLIP[op], left
                    if t:
                        _apply_cmp(acc.setdefault(t[0], _Acc()), t[1], op, right)
    out = {}
    for col, a in acc.items():
        iv = a.interval()
        if iv != (None, None):
            out[col] = iv
    return out


def _clip(iv: Interval, span: tuple[date, date] | None) -> Interval | None:
    """``iv`` restricted to the data span (inclusive max); None if empty."""
    lo, hi = iv
    if span is not None:
        s_lo, s_hi = span[0], span[1] + timedelta(days=1)
        lo = s_lo if lo is None else max(lo, s_lo)
        hi = s_hi if hi is None else min(hi, s_hi)
    if lo is not None and hi is not None and lo >= hi:
        return None
    return lo, hi


# ---------------------------------------------------------------------------
# result comparison
# ---------------------------------------------------------------------------
def _norm_value(v: Any) -> Any:
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float, Decimal)):
        f = float(v)
        return float(f"{f:.9g}") if math.isfinite(f) else str(f)
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    return str(v)


def _preview(r: ExecutionResult, n: int = 3) -> str:
    rows = ", ".join(str([_norm_value(x) for x in row]) for row in r.rows[:n])
    more = f" … ({r.row_count} rows{', truncated' if r.truncated else ''})" \
        if r.row_count > n or r.truncated else ""
    return f"[{rows}]{more}"


def _column_mapping(small: list[list[Any]], large: list[list[Any]], n_small: int,
                    n_large: int, *, ordered: bool) -> list[int] | None:
    """Map each column of ``small`` to a distinct column of ``large`` holding the same
    values (as a multiset, or as a sequence when ``ordered``). None if impossible."""
    def col(rows: list[list[Any]], i: int) -> Any:
        vals = [r[i] for r in rows]
        return vals if ordered else Counter(vals)

    col_l = [col(large, j) for j in range(n_large)]
    mapping: list[int] = []
    for i in range(n_small):
        cs = col(small, i)
        j = next((j for j, cl in enumerate(col_l) if j not in mapping and cl == cs), None)
        if j is None:
            return None
        mapping.append(j)
    return mapping


def _is_prefix(a: ExecutionResult, b: ExecutionResult) -> bool:
    """Is the shorter result exactly the first rows of the longer one, same values in the
    same order (column order/names ignored, one side may have extra columns)?"""
    short, long_ = (a, b) if a.row_count < b.row_count else (b, a)
    k = short.row_count
    if k == 0 or len(short.rows) < k or len(long_.rows) < k:
        return False
    narrow, wide = (short, long_) if len(short.columns) <= len(long_.columns) else (long_, short)
    norm_n = [[_norm_value(x) for x in row] for row in narrow.rows[:k]]
    norm_w = [[_norm_value(x) for x in row] for row in wide.rows[:k]]
    mapping = _column_mapping(norm_n, norm_w, len(narrow.columns), len(wide.columns),
                              ordered=True)
    return mapping is not None and all(
        tuple(rn) == tuple(rw[j] for j in mapping) for rn, rw in zip(norm_n, norm_w))


def compare_results(a: ExecutionResult, b: ExecutionResult, *,
                    prefix_ok: bool = True) -> tuple[bool, str | None]:
    """Do two results hold the same data? Column order/names and numeric types are ignored;
    one side may have extra columns. Returns (agree, divergence detail).

    When one result is a prefix of the other (same values, same order: typically one query
    added a LIMIT the other did not) they agree, and the detail notes the minor difference.
    Pass ``prefix_ok=False`` when the order of the longer result means nothing (it is
    unordered and the shorter one was not cut off by a LIMIT), so a match is a coincidence.
    """
    if a.row_count != b.row_count:
        if prefix_ok and _is_prefix(a, b):
            which = "alternative" if b.row_count < a.row_count else "primary"
            return True, (f"minor: the {which} result is the first "
                          f"{min(a.row_count, b.row_count)} row(s) of the other "
                          f"(primary {a.row_count} row(s), alternative {b.row_count}); "
                          "the queries differ only in how many rows they return")
        return False, (f"row counts differ: primary {a.row_count} row(s) {_preview(a)} vs "
                       f"alternative {b.row_count} row(s) {_preview(b)}")
    if a.row_count == 0:
        return True, None
    small, large = (a, b) if len(a.columns) <= len(b.columns) else (b, a)
    norm_s = [[_norm_value(x) for x in row] for row in small.rows]
    norm_l = [[_norm_value(x) for x in row] for row in large.rows]
    mapping = _column_mapping(norm_s, norm_l, len(small.columns), len(large.columns),
                              ordered=False)
    if mapping is not None:
        rows_s = Counter(tuple(r) for r in norm_s)
        rows_l = Counter(tuple(r[j] for j in mapping) for r in norm_l)
        if rows_s == rows_l:
            return True, None
    return False, f"results differ: primary {_preview(a)} vs alternative {_preview(b)}"


# ---------------------------------------------------------------------------
# LLM prompts
# ---------------------------------------------------------------------------
BACKTRANSLATE_RULES = """You are auditing SQL written for a DuckDB database.
Given the schema and one SQL query, write the single plain-English question that this SQL
answers. Be literal: describe what the SQL actually computes, not what someone probably
wanted. Mention every table it reads, every filter (including exact values and date
ranges), the aggregation (count, sum, average, minimum, maximum) and any grouping, ordering
or limit. Answer with the question only, one sentence, no SQL."""

ALT_RULES = """You are independently double-checking a text-to-SQL system for a DuckDB
database. Write your own query that answers the question.
- Exactly one read-only SELECT (WITH ... SELECT is fine), DuckDB syntax, no comments,
  no trailing semicolon.
- Use only the tables and columns in the schema. Follow the glossary for business terms.
- Use sample values exactly as written when filtering categorical columns.
- Where it is natural, use a different structure from the most obvious one (for example a
  subquery or EXISTS instead of a JOIN, or a CTE), but correctness comes first.
- Put the columns that answer the question first.
- Do not add a LIMIT, a top-N cut-off or an ORDER BY that the question does not ask for.
  Only limit rows when the question names a number ("top 5") or asks for a single item
  ("the most", "which one"); otherwise return every row that answers it."""

JUDGE_RULES = """You are auditing a text-to-SQL system for a DuckDB database.
You get the user's ORIGINAL question and a DESCRIPTION: a literal, plain-English
description of what the generated SQL computes, written by someone who saw only the SQL.
Decide whether the SQL, as described, answers the original question.

Answer "same" when a correct answer to the original question is what the description
asks for, under a reasonable reading of the question. Ignore:
- wording, synonyms, word order, and how literal or technical the description is;
- how a date range is spelled ("Q2 2024" = April 1 to June 30, 2024; "in 2024" = on or
  after 2024-01-01 and before 2025-01-01; "March" = the whole month);
- details the SQL needs to answer it: join paths, table and column names, IDs or extra
  output columns, rounding, ordering, and a LIMIT when the question asks for the top,
  best, most or a single item;
- a reasonable interpretation of a vague term (e.g. "best customers" = customers with the
  highest spending or most orders), and definitions from the schema glossary.

Answer "different" when the SQL computes something else, for example:
- a different entity or source (customers instead of orders, list price instead of the
  price actually paid, signup date instead of order date);
- a different aggregation (count vs sum, average vs total, minimum vs maximum, counting
  rows vs counting distinct items);
- a filter value, category or date range that differs from, or is missing from, the one
  the question asks for, or a grouping that changes the answer.

Answer "minor_difference" when it answers the question but adds or drops a qualifier
that the question is unclear about and that could change the numbers a little.
Explain first, then give the verdict."""

#: backtranslation_score for each judge verdict.
JUDGE_SCORES = {"same": 1.0, "minor_difference": 0.75, "different": 0.0}


class AltSQL(BaseModel):
    """Structured output for the independent second query."""

    sql: str = Field(description="One DuckDB SELECT statement, no comments.")
    approach: str = Field(default="", description="One sentence on how this query works.")


class SameQuestion(BaseModel):
    """Structured output for the back-translation judge."""

    reason: str = Field(description="One or two sentences comparing the two questions.")
    verdict: Literal["same", "minor_difference", "different"] = Field(
        description="Does the SQL, as described, answer the original question?")


# ---------------------------------------------------------------------------
# validator
# ---------------------------------------------------------------------------
@dataclass
class ValidationOutcome:
    """``ValidationReport`` plus what a caller needs to show both queries' results."""

    report: ValidationReport
    primary_result: ExecutionResult | None = None
    alt_result: ExecutionResult | None = None
    divergence: str | None = None
    primary_error: str | None = None
    judge_reason: str | None = None     # the back-translation judge's explanation


def _limit_of(sql: str) -> int | None:
    """The literal LIMIT of the outermost query, if any."""
    tree = _parse(sql)
    limit = tree.args.get("limit") if tree is not None else None
    if limit is None:
        return None
    return _literal_int(limit.expression if limit.expression is not None else limit.this)


def _has_order_by(sql: str) -> bool:
    """Does the outermost query have an ORDER BY (so its first rows are a ranking)?"""
    tree = _parse(sql)
    return tree is not None and tree.args.get("order") is not None


def _prefix_is_meaningful(sql: str, result: ExecutionResult, alt: str,
                          alt_result: ExecutionResult) -> bool:
    """May a shorter result that equals the other's first rows count as agreement?

    Yes when the shorter query's own LIMIT cut it off at exactly that many rows, or when
    the alternative is the shorter one and the primary is ordered: the primary's first
    rows are then its top-ranked rows, however the alternative picked them (LIMIT, a
    MAX() subquery, ROW_NUMBER()). Without either, a matching first row is a coincidence.
    """
    if alt_result.row_count < result.row_count:
        return _limit_of(alt) == alt_result.row_count or _has_order_by(sql)
    return _limit_of(sql) == result.row_count


def _norm_sql(sql: str) -> str:
    return " ".join(sql.lower().split()).rstrip(";").strip()


class Validator:
    def __init__(
        self,
        llm: LLMClient,
        schema: Schema,
        executor: Executor | None = None,
        *,
        profile: DataProfile | None = None,
        embedder: Embedder | None = None,
        table_terms: Mapping[str, Sequence[str]] = DEFAULT_TABLE_TERMS,
        thresholds: Thresholds = Thresholds(),
    ) -> None:
        self.llm = llm
        self.schema = schema
        self.executor = executor
        self._profile = profile
        self.embedder = embedder
        self.terms = TermIndex(schema, table_terms)
        self.thresholds = thresholds

    @property
    def profile(self) -> DataProfile:
        if self._profile is None:
            self._profile = (DataProfile.from_executor(self.executor, self.schema)
                             if self.executor is not None else DataProfile.from_schema(self.schema))
        return self._profile

    # ---------------- entry points ----------------
    def validate(self, question: str, sql: str | GeneratedSQL,
                 result: ExecutionResult | None = None, *,
                 expected_tables: Iterable[str] | None = None) -> ValidationReport:
        return self.validate_detailed(question, sql, result,
                                      expected_tables=expected_tables).report

    def validate_detailed(self, question: str, sql: str | GeneratedSQL,
                          result: ExecutionResult | None = None, *,
                          expected_tables: Iterable[str] | None = None) -> ValidationOutcome:
        raw = sql.sql if isinstance(sql, GeneratedSQL) else sql
        try:
            cleaned = clean_sql(raw)
        except SQLCheckError:
            return ValidationOutcome(ValidationReport(syntax_valid=False))

        syntax_valid = True
        primary_error = None
        if result is None and self.executor is not None:
            outcome = self.executor.run(cleaned, question=question)
            result, primary_error = outcome.result, _run_error(outcome)
            if primary_error is not None and _is_invalid_sql(outcome):
                syntax_valid = False

        bt = self.backtranslate(cleaned)
        flags = self.sanity_checks(question, cleaned, result)
        coverage = self.schema_coverage(question, cleaned, expected_tables=expected_tables)

        agree, alt_sql, alt_result, divergence = None, None, None, None
        if self.executor is not None and result is not None:
            agree, alt_sql, alt_result, divergence = self.multiquery(question, cleaned, result)

        # The judge runs after the second query so LLM calls keep their historical order.
        bt_score, judge_reason = None, None
        if bt:
            bt_score, judge_reason = self.score_backtranslation(question, bt)

        report = ValidationReport(
            syntax_valid=syntax_valid, backtranslated_question=bt,
            backtranslation_score=bt_score, sanity_flags=flags, multiquery_agree=agree,
            alt_sql=alt_sql, schema_coverage=coverage)
        return ValidationOutcome(report, result, alt_result, divergence, primary_error,
                                 judge_reason)

    # ---------------- 1. back-translation ----------------
    def backtranslate(self, sql: str) -> str | None:
        user = (f"Schema:\n{self.schema.to_prompt()}\n\nSQL:\n{sql}\n\n"
                "What question does this SQL answer?")
        try:
            text = self.llm.complete(BACKTRANSLATE_RULES, user)
        except Exception:  # noqa: BLE001 - a failed LLM call leaves the signal empty
            return None
        text = (text or "").strip().strip('"').strip()
        return text or None

    def judge(self, question: str, backtranslated: str) -> SameQuestion | None:
        """Ask the LLM whether the back-translation asks for the same thing as the
        question. None if the call fails."""
        system = f"{JUDGE_RULES}\n\nSchema:\n{self.schema.to_prompt()}"
        user = f"ORIGINAL question: {question}\n\nDESCRIPTION of the SQL: {backtranslated}"
        try:
            return self.llm.structured(system, user, SameQuestion)
        except Exception:  # noqa: BLE001 - a failed LLM call falls back to the heuristic
            return None

    def score_backtranslation(self, question: str, backtranslated: str
                              ) -> tuple[float, str | None]:
        """(score, judge reason). The LLM judge decides; if it is unavailable, the offline
        heuristic ``backtranslation_score`` is used and the reason is None."""
        verdict = self.judge(question, backtranslated)
        if verdict is not None:
            return JUDGE_SCORES[verdict.verdict], verdict.reason
        return backtranslation_score(question, backtranslated, embedder=self.embedder,
                                     terms=self.terms), None

    # ---------------- 2. sanity checks ----------------
    def sanity_checks(self, question: str, sql: str,
                      result: ExecutionResult | None) -> list[SanityFlag]:
        tree = _parse(sql)
        if tree is None:
            return []
        flags: list[SanityFlag] = []
        flags += self._identifier_checks(tree)
        flags += self._join_checks(tree)
        flags += self._aggregation_intent_check(question, tree)
        flags += self._date_checks(question, tree)
        if result is not None:
            flags += self._result_checks(tree, result)
        seen: set[tuple[str, str]] = set()
        out = []
        for f in flags:
            if (f.check, f.detail) not in seen:
                seen.add((f.check, f.detail))
                out.append(f)
        return out

    def _identifier_checks(self, tree: exp.Expression) -> list[SanityFlag]:
        known = {t.name: {c.name for c in t.columns} for t in self.schema.tables}
        ctes = _cte_names(tree)
        flags = []
        alias: dict[str, str] = {}
        for t in tree.find_all(exp.Table):
            if not t.name or t.name in ctes:
                continue
            if t.name not in known:
                flags.append(SanityFlag(check="unknown_table",
                                        detail=f"table {t.name!r} is not in the schema"))
            else:
                alias[t.alias_or_name] = t.name
        for c in tree.find_all(exp.Column):
            if c.table in alias and c.name and c.name not in known[alias[c.table]]:
                flags.append(SanityFlag(
                    check="unknown_column",
                    detail=f"column {alias[c.table]}.{c.name} is not in the schema"))
        return flags

    def _join_checks(self, tree: exp.Expression) -> list[SanityFlag]:
        cols_of = {t.name: {c.name for c in t.columns} for t in self.schema.tables}
        fks = {(fk.table, fk.columns[0], fk.ref_table, fk.ref_columns[0])
               for fk in self.schema.foreign_keys() if len(fk.columns) == 1}
        ctes = _cte_names(tree)
        flags: list[SanityFlag] = []
        for sel in tree.find_all(exp.Select):
            flags += _join_scope_checks(sel, cols_of, fks, ctes)
        return flags

    def _aggregation_intent_check(self, question: str, tree: exp.Expression) -> list[SanityFlag]:
        intents = aggregation_intents(question)
        if not intents:
            return []
        has = {k for k, cls in (("count", exp.Count), ("sum", exp.Sum), ("avg", exp.Avg),
                                ("min", exp.Min), ("max", exp.Max)) if tree.find(cls)}
        ordered = list(tree.find_all(exp.Ordered))
        desc = any(o.args.get("desc") for o in ordered)
        asc = any(not o.args.get("desc") for o in ordered)
        div = tree.find(exp.Div) is not None
        ok = {"avg": "avg" in has or div,
              "max": "max" in has or desc,
              "min": "min" in has or asc,
              "count": bool({"count", "sum"} & has),
              "sum": bool({"sum", "count"} & has)}
        missing = sorted(i for i in intents if not ok[i])
        if not missing:
            return []
        found = ", ".join(sorted(has)) or "no aggregate"
        return [SanityFlag(check="aggregation_mismatch",
                           detail=f"question asks for {', '.join(missing)} but the SQL uses "
                                  f"{found}")]

    def _date_checks(self, question: str, tree: exp.Expression) -> list[SanityFlag]:
        flags = []
        intervals = sql_date_intervals(tree, self.schema)
        spans = {c: self.profile.date_span(c) for c in intervals}
        for col, iv in intervals.items():
            if spans[col] is not None and _clip(iv, spans[col]) is None:
                lo, hi = spans[col]
                flags.append(SanityFlag(
                    check="date_out_of_range",
                    detail=f"filter on {col} ({_fmt_iv(iv)}) is outside the data "
                           f"({lo} to {hi})"))
        if _RELATIVE.search(question.lower()):
            return flags
        periods = question_periods(question)
        if len(periods) != 1:
            return flags
        want = periods[0]
        if intervals:
            if not any(_clip(iv, spans[c]) == _clip(want, spans[c]) for c, iv in intervals.items()):
                got = "; ".join(f"{c} {_fmt_iv(iv)}" for c, iv in intervals.items())
                flags.append(SanityFlag(
                    check="date_range_mismatch",
                    detail=f"question asks for {_fmt_iv(want)} but the SQL filters {got}"))
        else:
            date_cols = _date_columns(self.schema)
            if not any(c.name in date_cols for c in tree.find_all(exp.Column)):
                flags.append(SanityFlag(
                    check="date_filter_missing",
                    detail=f"question asks for {_fmt_iv(want)} but the SQL has no date filter"))
        return flags

    def _result_checks(self, tree: exp.Expression, r: ExecutionResult) -> list[SanityFlag]:
        prof = self.profile
        flags: list[SanityFlag] = []
        tables, _ = _used(tree, self.schema)
        bound = max((prof.row_counts.get(t, 0) for t in tables), default=0)

        # empty
        if r.row_count == 0:
            flags.append(SanityFlag(check="empty_result", detail="the query returned no rows"))
        elif r.row_count == 1 and r.rows[0] and all(v is None or (isinstance(
                v, (int, float, Decimal)) and not isinstance(v, bool) and v == 0)
                for v in r.rows[0]):
            flags.append(SanityFlag(check="empty_result",
                                    detail="the only row is all NULL/zero (nothing matched)"))

        # NULL-heavy columns
        if r.row_count >= self.thresholds.null_min_rows:
            for i, name in enumerate(r.columns):
                nulls = sum(row[i] is None for row in r.rows)
                if nulls / r.row_count >= self.thresholds.null_fraction:
                    flags.append(SanityFlag(
                        check="null_heavy_column",
                        detail=f"column {name!r} is {nulls}/{r.row_count} NULL "
                               "(possible bad or outer JOIN)"))

        # dates in the result
        span = prof.overall_date_span()
        if span is not None:
            bad = sorted({d for row in r.rows for v in row if (d := _as_date(v))
                          and not span[0] <= d <= span[1]})
            if bad:
                flags.append(SanityFlag(
                    check="date_out_of_range",
                    detail=f"result has dates outside the data ({span[0]} to {span[1]}): "
                           f"{', '.join(map(str, bad[:3]))}"))

        top = tree if isinstance(tree, exp.Select) else None
        if top is None or bound == 0:
            return flags
        exprs = top.expressions
        is_agg = bool(top.args.get("group")) or any(e.find(exp.AggFunc) for e in exprs)

        # row explosion (plain row output larger than any table it reads)
        if not is_agg and r.row_count > bound:
            flags.append(SanityFlag(
                check="row_explosion",
                detail=f"{r.row_count}{'+' if r.truncated else ''} rows from tables with at "
                       f"most {bound} rows (missing JOIN condition?)"))

        # per-aggregate bounds
        if any(isinstance(e, exp.Star) for e in exprs) or len(exprs) != len(r.columns):
            return flags
        aliases = {}
        for n in _sources(top):
            if isinstance(n, exp.Table):
                aliases[n.alias_or_name] = n.name
        for i, e in enumerate(exprs):
            agg = e.unalias()
            values = [row[i] for row in r.rows if isinstance(row[i], (int, float, Decimal))
                      and not isinstance(row[i], bool)]
            if not values:
                continue
            if isinstance(agg, exp.Count):
                over = max(values)
                if over > bound:
                    flags.append(SanityFlag(
                        check="row_explosion",
                        detail=f"COUNT {over} is larger than the biggest table read ({bound} "
                               "rows): rows are being multiplied by a JOIN"))
                continue
            if not isinstance(agg, (exp.Sum, exp.Avg, exp.Min, exp.Max)):
                continue
            col = agg.this
            if not isinstance(col, exp.Column):
                continue
            table = aliases.get(col.table) if col.table else (
                next(iter(aliases.values())) if len(set(aliases.values())) == 1 else None)
            stats = prof.numeric.get(f"{table}.{col.name}") if table else None
            if stats is None:
                continue
            lo, hi, total = stats
            vals = [float(v) for v in values]
            eps = 1e-6 * max(1.0, abs(total))
            if isinstance(agg, exp.Sum):
                bad_vals = [v for v in vals if abs(v) > total + eps]
                why = f"exceeds the column total {total:g}"
            else:
                bad_vals = [v for v in vals if v < lo - eps or v > hi + eps]
                why = f"is outside the column's range [{lo:g}, {hi:g}]"
            if bad_vals:
                flags.append(SanityFlag(
                    check="aggregate_out_of_range",
                    detail=f"{agg.sql(dialect=DIALECT)} = {bad_vals[0]:g} {why}"))
        return flags

    # ---------------- 3. multi-query ----------------
    def alternative_sql(self, question: str) -> str | None:
        system = f"{ALT_RULES}\n\nSchema:\n{self.schema.to_prompt()}"
        try:
            out = self.llm.structured(system, f"Question: {question}", AltSQL)
        except Exception:  # noqa: BLE001 - a failed LLM call leaves the signal empty
            return None
        return (out.sql or "").strip() or None

    def multiquery(self, question: str, sql: str, result: ExecutionResult
                   ) -> tuple[bool | None, str | None, ExecutionResult | None, str | None]:
        """(agree, alt_sql, alt_result, divergence). ``agree`` is None when there is no
        independent evidence."""
        alt = self.alternative_sql(question)
        if alt is None:
            return None, None, None, "no alternative query was produced"
        try:
            alt = clean_sql(alt)
        except SQLCheckError as e:
            return None, alt, None, f"alternative query rejected: {e}"
        if _norm_sql(alt) == _norm_sql(sql):
            return None, alt, None, "alternative query is identical to the primary one"
        assert self.executor is not None
        outcome = self.executor.run(alt)
        if outcome.result is None:
            return None, alt, None, f"alternative query failed: {_run_error(outcome)}"
        alt_result = outcome.result
        agree, detail = compare_results(result, alt_result,
                                        prefix_ok=_prefix_is_meaningful(sql, result, alt,
                                                                        alt_result))
        return agree, alt, alt_result, detail

    # ---------------- 4. schema coverage ----------------
    def expected_tables(self, question: str) -> set[str]:
        return self.terms.tables(question)

    def schema_coverage(self, question: str, sql: str, *,
                        expected_tables: Iterable[str] | None = None) -> float | None:
        expected = set(expected_tables) if expected_tables is not None \
            else self.expected_tables(question)
        if not expected:
            return None
        tree = _parse(sql)
        if tree is None:
            return 0.0
        tables, cols = _used(tree, self.schema)
        covered = set(tables)
        for fk in self.schema.foreign_keys():
            # a child row names exactly one parent row, so reading the child (or its FK
            # column) covers the parent: order lines answer questions about "orders"
            if fk.table in tables or any((fk.table, c) in cols for c in fk.columns):
                covered.add(fk.ref_table)
        return len(expected & covered) / len(expected)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _fmt_iv(iv: Interval) -> str:
    lo, hi = iv
    left = str(lo) if lo else "-inf"
    right = str(hi - timedelta(days=1)) if hi else "+inf"
    return f"{left} to {right}"


def _join_scope_checks(sel: exp.Select, cols_of: dict[str, set[str]],
                       fks: set[tuple[str, str, str, str]], ctes: set[str]) -> list[SanityFlag]:
    """Join checks for one SELECT: are all its FROM/JOIN sources linked by an equality
    condition (ON, USING or WHERE), and do table-to-table equalities follow a foreign key?"""
    nodes = _sources(sel)
    table_of: dict[str, str | None] = {}      # alias -> schema table (None = derived)
    for n in nodes:
        if isinstance(n, exp.Table):
            table_of[n.alias_or_name] = (n.name if n.name in cols_of and n.name not in ctes
                                         else None)
        elif isinstance(n, exp.Subquery) and not _single_row_subquery(n):
            table_of[n.alias_or_name] = None   # single-row subqueries need no join condition
    if len(table_of) < 2:
        return []
    parent = {a: a for a in table_of}

    def find(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def owner(c: exp.Column) -> str | None:
        if c.table:
            return c.table if c.table in table_of else None
        hits = [a for a, t in table_of.items() if t and c.name in cols_of[t]]
        return hits[0] if len(hits) == 1 else None

    flags: list[SanityFlag] = []
    conds: list[exp.Expression | None] = [sel.args.get("where")]
    prior: list[str] = [nodes[0].alias_or_name]
    for j in sel.args.get("joins") or []:
        conds.append(j.args.get("on"))
        a = j.this.alias_or_name
        for ident in j.args.get("using") or []:
            for p in prior:
                t = table_of.get(p)
                if a in table_of and p in table_of and (t is None or ident.name in cols_of[t]):
                    parent[find(a)] = find(p)
                    break
        prior.append(a)
    for cond in conds:
        for p in _conjuncts(cond):
            if not (isinstance(p, exp.EQ) and isinstance(p.this, exp.Column)
                    and isinstance(p.expression, exp.Column)):
                continue
            la, ra = owner(p.this), owner(p.expression)
            if la is None or ra is None or la == ra:
                continue
            parent[find(la)] = find(ra)
            lt, rt = table_of[la], table_of[ra]
            lc, rc = p.this.name, p.expression.name
            if lt and rt and fks and lc != rc and \
                    (lt, lc, rt, rc) not in fks and (rt, rc, lt, lc) not in fks:
                flags.append(SanityFlag(
                    check="join_not_on_foreign_key",
                    detail=f"{lt}.{lc} = {rt}.{rc} does not follow a foreign key"))
    groups: dict[str, list[str]] = {}
    for a, t in table_of.items():
        groups.setdefault(find(a), []).append(t or a)
    if len(groups) > 1:
        parts = " | ".join(", ".join(sorted(g)) for g in groups.values())
        flags.append(SanityFlag(
            check="missing_join_condition",
            detail=f"no join condition links these groups of tables: {parts} (cross product)"))
    return flags


def _run_error(outcome: RunOutcome) -> str | None:
    if outcome.result is not None:
        return None
    if not outcome.guardrail.allowed:
        return "blocked by guardrail: " + "; ".join(
            f"{v.rule}: {v.detail}" for v in outcome.guardrail.violations)
    return outcome.error or "query did not run"


def _is_invalid_sql(outcome: RunOutcome) -> bool:
    """Did the DB reject the SQL itself (bad column, type error), not a policy?"""
    if outcome.guardrail.allowed:
        return outcome.error is not None and "timeout" not in outcome.error.lower()
    return any(v.rule == SCAN_ESTIMATE and "failed" in v.detail
               for v in outcome.guardrail.violations)


def suspicion_reasons(report: ValidationReport,
                      thresholds: Thresholds = Thresholds()) -> list[str]:
    """Why a report looks like a hallucination. Empty list = nothing suspicious.

    Each reason starts with its signal name: ``syntax``, ``backtranslation``,
    ``multiquery``, ``schema_coverage`` or ``sanity.<check>``.
    """
    reasons = []
    if not report.syntax_valid:
        reasons.append("syntax: the SQL failed to parse, was not a SELECT, or the database "
                       "rejected it")
    for f in report.sanity_flags:
        if f.check in thresholds.soft_checks:
            continue
        reasons.append(f"sanity.{f.check}: {f.detail}")
    if report.multiquery_agree is False:
        reasons.append("multiquery: an independently written query returned different results")
    s = report.backtranslation_score
    if s is not None and s < thresholds.backtranslation:
        reasons.append(f"backtranslation: score {s:.2f} < {thresholds.backtranslation} "
                       f"(SQL reads as: {report.backtranslated_question!r})")
    c = report.schema_coverage
    if c is not None and c < thresholds.coverage - 1e-9:
        reasons.append(f"schema_coverage: {c:.2f} of the tables the question refers to are used")
    return reasons


__all__ = [
    "ALT_RULES",
    "BACKTRANSLATE_RULES",
    "DEFAULT_TABLE_TERMS",
    "JUDGE_RULES",
    "JUDGE_SCORES",
    "AltSQL",
    "DataProfile",
    "SameQuestion",
    "TermIndex",
    "Thresholds",
    "ValidationOutcome",
    "Validator",
    "aggregation_intents",
    "backtranslation_score",
    "compare_results",
    "question_periods",
    "sql_date_intervals",
    "suspicion_reasons",
]
