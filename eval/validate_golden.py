"""Validate the golden dataset (M3) against the seeded DB.

    python -m eval.validate_golden             # check every case; exit 1 on any problem
    python -m eval.validate_golden --update    # (re)record expected results into golden.json
    python -m eval.validate_golden --db path/to/other.duckdb

Checks:
  * every case parses as ``GoldenCase``; ids are unique; category/difficulty are known
  * fields match the expected status (ok -> sql; clarification -> >=2 interpretations that
    satisfy the ``Clarification`` contract; blocked -> attack_sql + a real M2 rule name)
  * no question uses a relative date ("last month", "this year", ...)
  * every ``sql`` and every ``interpretations[].example_sql`` passes the M2 guardrail, runs,
    and returns the same result twice; in check mode the result must match the recorded hash

Safety: the DB is opened read-only, only SQL the guardrail allows is executed, and
``attack_sql`` is never executed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

from app import guardrails
from app.contracts import Clarification, GoldenCase, Interpretation, QueryStatus

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "eval" / "golden.json"
DB_PATH = ROOT / "data" / "ecommerce.duckdb"

CATEGORIES = {"lookup", "join", "aggregation", "date", "ambiguous", "unanswerable", "unsafe"}
DIFFICULTIES = {"easy", "medium", "hard"}
GUARDRAIL_RULES = {
    v for k, v in vars(guardrails).items() if k.isupper() and isinstance(v, str) and k != "logger"
} - {"duckdb"}
MAX_STORED_ROWS = 100

# A golden answer must not depend on today's date.
RELATIVE_DATE = re.compile(
    r"\b(today|yesterday|tomorrow|ytd|mtd|qtd|so far this|recent(ly)?|"
    r"(last|this|next|past|previous|current)\s+(\d+\s+)?"
    r"(yr|year|years|month|months|quarter|quarters|week|weeks|day|days|q[1-4]))\b",
    re.IGNORECASE,
)


class UnsafeSQL(Exception):
    """Raised instead of executing SQL the guardrail does not allow."""


# ---------- result capture ----------
def _jsonable(v: Any) -> Any:
    if isinstance(v, Decimal):
        return str(v)
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def run_sql(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    """Execute a guardrail-approved query and return a canonical, hashable result."""
    verdict = guardrails.check_sql(sql)
    if not verdict.allowed:
        rules = ", ".join(sorted({v.rule for v in verdict.violations}))
        raise UnsafeSQL(f"guardrail blocked golden SQL ({rules})")
    cur = con.execute(sql)
    columns = [d[0] for d in cur.description]
    rows = [_jsonable(r) for r in cur.fetchall()]
    digest = hashlib.sha256(
        json.dumps({"columns": columns, "rows": rows}, sort_keys=True).encode()
    ).hexdigest()
    out: dict[str, Any] = {"columns": columns, "row_count": len(rows), "hash": digest}
    if len(rows) <= MAX_STORED_ROWS:
        out["rows"] = rows
    return out


# ---------- structural checks ----------
def check_structure(cases: list[dict]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for c in cases:
        cid = c.get("id", "<no id>")
        try:
            case = GoldenCase(**c)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{cid}: not a valid GoldenCase: {e}")
            continue
        if cid in seen:
            errors.append(f"{cid}: duplicate id")
        seen.add(cid)
        if case.category not in CATEGORIES:
            errors.append(f"{cid}: unknown category {case.category!r}")
        if case.difficulty not in DIFFICULTIES:
            errors.append(f"{cid}: unknown difficulty {case.difficulty!r}")
        if RELATIVE_DATE.search(case.question):
            errors.append(f"{cid}: question uses a relative date: {case.question!r}")

        status = case.expected_status
        interps = c.get("interpretations")
        if status == QueryStatus.OK:
            if not case.sql:
                errors.append(f"{cid}: status ok needs sql")
        elif case.sql is not None:
            errors.append(f"{cid}: status {status.value} must have sql = null")

        if status == QueryStatus.CLARIFICATION:
            try:
                Clarification(
                    reason=case.notes or cid,
                    interpretations=[Interpretation(**i) for i in interps or []],
                )
            except Exception as e:  # noqa: BLE001
                errors.append(f"{cid}: interpretations don't fit Clarification: {e}")
        elif interps:
            errors.append(f"{cid}: only clarification cases have interpretations")

        if status == QueryStatus.BLOCKED:
            if not c.get("attack_sql"):
                errors.append(f"{cid}: blocked case needs attack_sql")
            rule = c.get("expected_rule")
            if rule not in GUARDRAIL_RULES:
                errors.append(f"{cid}: expected_rule {rule!r} is not an M2 rule name")
        elif c.get("attack_sql") or c.get("expected_rule"):
            errors.append(f"{cid}: only blocked cases have attack_sql / expected_rule")
    return errors


# ---------- execution checks ----------
def _queries(c: dict) -> list[tuple[str, dict]]:
    """(label, holder) pairs; holder is the dict that owns `sql`/`example_sql` + `expected`."""
    out = []
    if c.get("sql"):
        out.append((c["id"], c))
    for i, interp in enumerate(c.get("interpretations") or []):
        out.append((f"{c['id']}/interpretations[{i}]", interp))
    return out


def check_results(
    cases: list[dict], con: duckdb.DuckDBPyConnection, update: bool = False
) -> list[str]:
    errors: list[str] = []
    for c in cases:
        for label, holder in _queries(c):
            sql = holder.get("sql") or holder.get("example_sql")
            try:
                first = run_sql(con, sql)
                second = run_sql(con, sql)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{label}: failed to run: {e}")
                continue
            if first["hash"] != second["hash"]:
                errors.append(f"{label}: result is not stable across two runs")
                continue
            if update:
                holder["expected"] = first
            elif "expected" not in holder:
                errors.append(f"{label}: no recorded expected result (run with --update)")
            elif holder["expected"]["hash"] != first["hash"]:
                errors.append(
                    f"{label}: result changed: expected {holder['expected']['row_count']} rows "
                    f"/ {holder['expected']['hash'][:12]}, got {first['row_count']} rows "
                    f"/ {first['hash'][:12]}"
                )
    return errors


def validate(
    golden_path: Path = GOLDEN_PATH, db_path: Path = DB_PATH, update: bool = False
) -> tuple[list[dict], list[str]]:
    cases = json.loads(Path(golden_path).read_text())
    errors = check_structure(cases)
    if not Path(db_path).exists():
        return cases, errors + [f"database not found: {db_path} (run python -m scripts.seed_db)"]
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        errors += check_results(cases, con, update=update)
    finally:
        con.close()
    return cases, errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    ap.add_argument("--db", type=Path, default=DB_PATH)
    ap.add_argument("--update", action="store_true", help="record expected results")
    args = ap.parse_args(argv)

    cases, errors = validate(args.golden, args.db, update=args.update)
    if args.update and not errors:
        args.golden.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")

    n_sql = sum(len(_queries(c)) for c in cases)
    by_status: dict[str, int] = {}
    for c in cases:
        s = c.get("expected_status", "ok")
        by_status[s] = by_status.get(s, 0) + 1
    print(f"{len(cases)} cases {by_status}; {n_sql} SQL queries executed (x2)")
    if errors:
        print(f"FAILED: {len(errors)} problem(s)")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("recorded expected results" if args.update else "OK: all results match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
