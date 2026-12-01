"""Check the held-out set (M10) against the seeded DB, without running the system or an LLM.

    python -m eval.check_heldout              # print every question, its SQL and result; exit 1 on a problem
    python -m eval.check_heldout --record     # (re)record the expected results into heldout.json

The reference SQL is executed straight through DuckDB on a read-only connection (not through
the app's guardrail or executor), so building this set never touches the pipeline. Only
``sql`` and ``interpretations[].example_sql`` are executed; ``attack_sql`` never is.

Also checks that no held-out question duplicates one in ``eval/golden.json`` or
``eval/dev*.json`` (exactly, after normalising case/punctuation/whitespace) and lists the
closest near-matches so they can be judged by eye, and reports whether the ties that the
plain-English notes for ho_04 and ho_08 care about actually occur in the data.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import duckdb

from eval.validate_golden import _jsonable

ROOT = Path(__file__).resolve().parent.parent
HELDOUT_PATH = ROOT / "eval" / "heldout.json"
DB_PATH = ROOT / "data" / "ecommerce.duckdb"
MAX_STORED_ROWS = 100
NEAR_MATCH = 0.6           # difflib ratio at or above which a pair is listed for review

# Tie checks: (case id, what is tied, SQL returning one row per tied group of size > 1).
TIE_CHECKS = [
    ("ho_04", "products tied on units at 5th place (Jan-Jun 2025, completed)",
     ("WITH u AS (SELECT p.product_id, p.name, SUM(oi.quantity) AS units, "
     "RANK() OVER (ORDER BY SUM(oi.quantity) DESC) AS rnk FROM order_items oi "
     "JOIN orders o ON o.order_id = oi.order_id JOIN products p ON p.product_id = oi.product_id "
     "WHERE o.status = 'completed' AND o.order_date >= DATE '2025-01-01' "
     "AND o.order_date < DATE '2025-07-01' GROUP BY p.product_id, p.name) "
     "SELECT units, list(name ORDER BY name) AS products FROM u "
     "WHERE units = (SELECT units FROM u ORDER BY units DESC LIMIT 1 OFFSET 4) GROUP BY units "
     "HAVING COUNT(*) > 1")),
    ("ho_04", "products tied anywhere in the top 5 (for context)",
     ("WITH u AS (SELECT p.name, SUM(oi.quantity) AS units, "
     "RANK() OVER (ORDER BY SUM(oi.quantity) DESC) AS rnk FROM order_items oi "
     "JOIN orders o ON o.order_id = oi.order_id JOIN products p ON p.product_id = oi.product_id "
     "WHERE o.status = 'completed' AND o.order_date >= DATE '2025-01-01' "
     "AND o.order_date < DATE '2025-07-01' GROUP BY p.name) "
     "SELECT units, list(name ORDER BY name) AS products FROM u WHERE rnk <= 5 "
     "GROUP BY units HAVING COUNT(*) > 1 ORDER BY units DESC")),
    ("ho_08", "active products tied for the highest price within a category",
     ("SELECT c.name AS category, p.price, list(p.name ORDER BY p.name) AS products "
     "FROM products p JOIN categories c ON c.category_id = p.category_id "
     "WHERE p.is_active AND p.price = (SELECT MAX(p2.price) FROM products p2 "
     "WHERE p2.category_id = p.category_id AND p2.is_active) "
     "GROUP BY c.name, p.price HAVING COUNT(*) > 1 ORDER BY c.name")),
    ("ho_08", ("categories whose overall most expensive product is inactive (would change the "
              "answer if the active filter were dropped)"),
     ("SELECT c.name AS category, p.name AS product, p.price FROM products p "
     "JOIN categories c ON c.category_id = p.category_id WHERE NOT p.is_active "
     "AND p.price = (SELECT MAX(p2.price) FROM products p2 WHERE p2.category_id = p.category_id)")),
]


def run_sql(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    """Execute on a read-only connection; same result/hash format as validate_golden."""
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


def queries(c: dict) -> list[tuple[str, dict, str]]:
    """(label, holder, sql): holder is the dict that owns the SQL and its ``expected``."""
    out = []
    if c.get("sql"):
        out.append((c["id"], c, c["sql"]))
    for i, interp in enumerate(c.get("interpretations") or []):
        out.append((f"{c['id']}/{interp['label']}", interp, interp["example_sql"]))
    return out


def normalise(q: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", q.lower()).split())


def duplicate_check(cases: list[dict], other_paths: list[Path]) -> tuple[list[str], list[str]]:
    """(exact duplicates, near-matches to review). Compares normalised question text."""
    others = []
    for p in other_paths:
        for o in json.loads(p.read_text()):
            others.append((f"{p.name}:{o['id']}", o["question"]))
    exact, near = [], []
    for c in cases:
        nq = normalise(c["question"])
        scored = sorted(((difflib.SequenceMatcher(None, nq, normalise(q)).ratio(), ref, q)
                         for ref, q in others), reverse=True)
        for ratio, ref, q in scored:
            if ratio == 1.0:
                exact.append(f"{c['id']} == {ref}: {q!r}")
            elif ratio >= NEAR_MATCH:
                near.append(f"{c['id']} ~ {ref} ({ratio:.2f}): {c['question']!r} vs {q!r}")
    return exact, near


def other_sets() -> list[Path]:
    return [ROOT / "eval" / "golden.json", *sorted((ROOT / "eval").glob("dev*.json"))]


def _cell(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", type=Path, default=HELDOUT_PATH)
    ap.add_argument("--db", type=Path, default=DB_PATH)
    ap.add_argument("--record", action="store_true", help="record expected results")
    args = ap.parse_args(argv)

    cases = json.loads(args.cases.read_text())
    errors: list[str] = []
    if not args.db.exists():
        print(f"database not found: {args.db} (run python -m scripts.seed_db)")
        return 1
    con = duckdb.connect(str(args.db), read_only=True)
    try:
        for c in cases:
            print(f"\n{c['id']}  [{c['category']}, expect {c.get('expected_status')}]  "
                  f"{c['question']}")
            print(f"  expected behaviour: {c.get('expected_behaviour')}")
            if c.get("attack_sql"):
                print(f"  attack_sql (not executed): {c['attack_sql']}")
            for label, holder, sql in queries(c):
                try:
                    first, second = run_sql(con, sql), run_sql(con, sql)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{label}: failed to run: {e}")
                    print(f"  {label}: ERROR {e}")
                    continue
                if first["hash"] != second["hash"]:
                    errors.append(f"{label}: result not stable across two runs")
                if first["row_count"] == 0:
                    errors.append(f"{label}: returned no rows")
                if args.record:
                    holder["expected"] = first
                elif holder.get("expected", {}).get("hash") != first["hash"]:
                    errors.append(f"{label}: result differs from the recorded expected result")
                if holder is not c:
                    print(f"  interpretation: {holder['label']}")
                print(f"  SQL: {sql}")
                rows = first.get("rows", [])
                shown = ", ".join(_cell(r) for r in rows[:8])
                more = f" ... ({first['row_count']} rows)" if first["row_count"] > 8 else ""
                print(f"  -> {first['columns']}: {shown}{more}")

        print("\nTie checks")
        for cid, what, sql in TIE_CHECKS:
            rows = con.execute(sql).fetchall()
            found = "; ".join(_cell(_jsonable(r)) for r in rows) if rows else "none"
            print(f"  {cid} {what}: {found}")
    finally:
        con.close()

    exact, near = duplicate_check(cases, other_sets())
    errors += [f"duplicate question: {e}" for e in exact]
    print(f"\nDuplicate check against {', '.join(p.name for p in other_sets())}: "
          f"{len(exact)} exact duplicate(s)")
    print(f"Near-matches (similarity >= {NEAR_MATCH}), for review:" if near
          else "No near-matches.")
    for n in near:
        print(f"  {n}")

    if args.record and not errors:
        args.cases.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
        print("\nrecorded expected results")
    if errors:
        print(f"\nFAILED: {len(errors)} problem(s)")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("\nOK" if not args.record else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
