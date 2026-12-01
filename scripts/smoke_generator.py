"""Smoke test: run simple golden cases through the real LLM + generator and report
execution match.

    python -m scripts.smoke_generator                  # lookup + join cases
    python -m scripts.smoke_generator --ids lookup_01 join_03 -v
    python -m scripts.smoke_generator --out data/smoke.json

Needs a provider key in .env (``LLM_PROVIDER``, ``OPENAI_API_KEY``/``ANTHROPIC_API_KEY``,
``LLM_MODEL``). This makes real, billed API calls: one or two per case.

Execution match: the generated SQL and the golden SQL both go through the M5
executor (guardrail + read-only DB), and their result rows are compared. Two scores:

* strict: same rows with the same columns in the same column order.
* lenient: some subset of the generated columns (in any column order) reproduces
  the golden rows exactly, so extra columns are allowed.

In both, column names are ignored (aliases differ), row order matters only when
the golden SQL has a top-level ORDER BY, and numbers are rounded to 4 decimals.

This is a smoke check, not the eval (M9). Do not tune prompts or few-shots to
make these cases pass: the golden set has to stay a held-out measure.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import Counter
from datetime import date, datetime
from datetime import time as dtime
from decimal import Decimal
from pathlib import Path
from typing import Any

import sqlglot
from dotenv import load_dotenv
from sqlglot import exp

from app.contracts import Clarification, GeneratedSQL, Unanswerable
from app.executor import Executor
from app.generator import GenerationError, Generator, is_refusal
from app.llm import get_client
from app.schema import introspect

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "eval" / "golden.json"
DB_PATH = ROOT / "data" / "ecommerce.duckdb"
SIMPLE_CATEGORIES = ("lookup", "join")


# ---------- result comparison ----------
def _norm(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float, Decimal)):
        f = round(float(v), 4)
        return int(f) if f.is_integer() else f
    if isinstance(v, (date, datetime, dtime)):
        return v.isoformat()
    if isinstance(v, (list, tuple)):
        return tuple(_norm(x) for x in v)
    return v


def _ordered(sql: str) -> bool:
    tree = sqlglot.parse_one(sql, dialect="duckdb")
    return tree.args.get("order") is not None if isinstance(tree, exp.Query) else False


def results_match(expected: list[list[Any]], got: list[list[Any]], *, ordered: bool) -> bool:
    exp_rows = [_norm(r) for r in expected]
    got_rows = [_norm(r) for r in got]
    if ordered:
        return exp_rows == got_rows
    return Counter(map(repr, exp_rows)) == Counter(map(repr, got_rows))


MAX_COLUMN_MAPPINGS = 10_000


def lenient_match(expected: list[list[Any]], got: list[list[Any]], *, ordered: bool) -> bool:
    """True if some injective mapping of golden columns onto generated columns makes
    the generated rows, projected onto those columns, equal the golden rows."""
    if len(expected) != len(got):
        return False
    if not expected:
        return True
    exp_rows = [_norm(r) for r in expected]
    got_rows = [_norm(r) for r in got]
    n_exp, n_got = len(exp_rows[0]), len(got_rows[0])
    if n_got < n_exp:
        return False

    def col(rows: list[tuple], j: int) -> Any:
        vals = [r[j] for r in rows]
        return vals if ordered else Counter(map(repr, vals))

    # a golden column can only map to a generated column with the same values
    candidates = [[k for k in range(n_got) if col(got_rows, k) == col(exp_rows, j)]
                  for j in range(n_exp)]
    if any(not c for c in candidates):
        return False
    for mapping in itertools.islice(itertools.product(*candidates), MAX_COLUMN_MAPPINGS):
        if len(set(mapping)) != n_exp:
            continue
        projected = [[r[k] for k in mapping] for r in got_rows]
        if results_match([list(r) for r in exp_rows], projected, ordered=ordered):
            return True
    return False


# ---------- one case ----------
def run_case(case: dict, gen: Generator, ex: Executor) -> dict[str, Any]:
    out: dict[str, Any] = {"id": case["id"], "category": case["category"],
                           "question": case["question"], "golden_sql": case["sql"]}
    t0 = time.perf_counter()
    try:
        answer = gen.generate(case["question"])
    except GenerationError as e:
        return {**out, "outcome": "generation_error", "detail": str(e)}
    except Exception as e:  # noqa: BLE001  (API/network errors: report, keep going)
        return {**out, "outcome": "llm_error", "detail": f"{type(e).__name__}: {e}"}
    out["gen_ms"] = round((time.perf_counter() - t0) * 1000)

    if isinstance(answer, Clarification):
        return {**out, "outcome": "clarification", "detail": answer.reason}
    if isinstance(answer, Unanswerable):
        kind = "refused" if is_refusal(answer) else "unanswerable"
        return {**out, "outcome": kind, "detail": answer.reason}
    assert isinstance(answer, GeneratedSQL)
    out["sql"] = answer.sql

    got = ex.run(answer.sql, question=case["question"])
    if got.result is None:
        reasons = [v.rule for v in got.guardrail.violations]
        return {**out, "outcome": "blocked" if reasons else "exec_error",
                "detail": ", ".join(reasons) or got.error}
    ref = ex.run(case["sql"], question=case["question"])
    if ref.result is None:  # golden SQL should always run; flag loudly if not
        return {**out, "outcome": "golden_error", "detail": ref.error}

    ordered = _ordered(case["sql"])
    strict = results_match(ref.result.rows, got.result.rows, ordered=ordered)
    lenient = strict or lenient_match(ref.result.rows, got.result.rows, ordered=ordered)
    outcome = "match" if strict else "lenient_match" if lenient else "mismatch"
    out.update(outcome=outcome,
               expected_rows=ref.result.row_count, got_rows=got.result.row_count)
    if not strict:
        out["expected_head"] = [list(_norm(r)) for r in ref.result.rows[:3]]
        out["got_head"] = [list(_norm(r)) for r in got.result.rows[:3]]
    return out


# ---------- main ----------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", type=Path, default=DB_PATH)
    ap.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    ap.add_argument("--categories", nargs="+", default=list(SIMPLE_CATEGORIES))
    ap.add_argument("--ids", nargs="+", help="only these case ids")
    ap.add_argument("--provider", help="override LLM_PROVIDER")
    ap.add_argument("--model", help="override LLM_MODEL")
    ap.add_argument("--out", type=Path, help="write per-case results as JSON")
    ap.add_argument("-v", "--verbose", action="store_true", help="print SQL for every case")
    args = ap.parse_args(argv)

    load_dotenv(ROOT / ".env")
    cases = [c for c in json.loads(args.golden.read_text())
             if c["category"] in args.categories and c.get("expected_status") == "ok"
             and c.get("sql")]
    if args.ids:
        cases = [c for c in cases if c["id"] in set(args.ids)]
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 2

    kw = {"model": args.model} if args.model else {}
    llm = get_client(args.provider, **kw)
    schema = introspect(f"duckdb:///{args.db}")
    gen = Generator(llm, schema)
    print(f"{llm!r}  db={args.db}  cases={len(cases)} ({', '.join(args.categories)})\n")

    results = []
    with Executor(args.db) as ex:
        for case in cases:
            r = run_case(case, gen, ex)
            results.append(r)
            mark = {"match": "PASS", "lenient_match": "LENI"}.get(r["outcome"], "FAIL")
            print(f"{mark}  {r['id']:<12} {r['outcome']:<14} {case['question']}")
            if args.verbose or r["outcome"] != "match":
                if r.get("sql"):
                    print(f"      got:    {' '.join(r['sql'].split())}")
                    print(f"      golden: {' '.join(case['sql'].split())}")
                if r.get("detail"):
                    print(f"      detail: {r['detail']}")
                if "got_head" in r:
                    print(f"      rows:   expected {r['expected_rows']} {r['expected_head']}"
                          f" / got {r['got_rows']} {r['got_head']}")

    def score(rs: list[dict], outcomes: tuple[str, ...]) -> str:
        n = sum(r["outcome"] in outcomes for r in rs)
        return f"{n}/{len(rs)} ({n / len(rs):.0%})"

    strict, lenient = ("match",), ("match", "lenient_match")
    print(f"\nExecution match       {'strict':<14} lenient")
    for cat in args.categories:
        rs = [r for r in results if r["category"] == cat]
        if rs:
            print(f"  {cat:<19} {score(rs, strict):<14} {score(rs, lenient)}")
    print(f"  {'overall':<19} {score(results, strict):<14} {score(results, lenient)}")
    print("Outcomes: " + ", ".join(f"{k}={v}" for k, v in
                                    sorted(Counter(r["outcome"] for r in results).items())))

    if args.out:
        args.out.write_text(json.dumps(results, indent=2, default=str))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
