"""Hallucination-detection test: plant bad variants of golden SQL and see if M6 flags them.

    python -m eval.hallucination                 # all golden cases with SQL; real, billed LLM
    python -m eval.hallucination --ids agg_01 date_02 --out /tmp/h.json

(``python -m eval.run_eval`` runs this too and puts it in the report.)

For every golden case with verified SQL, four kinds of bad variant are made with sqlglot:

* ``wrong_table``: one table (FROM, JOIN or subquery) is swapped for another schema table.
* ``wrong_aggregation``: the first aggregate is swapped (SUM<->AVG, MIN<->MAX,
  COUNT(DISTINCT x) -> COUNT(x), COUNT(*) -> COUNT(DISTINCT <foreign key>)).
* ``dropped_join_condition``: the key equality of the first join is removed (a cross
  join if nothing else is left in ON).
* ``wrong_date_range``: every year in the SQL is shifted by one (back if it names the
  last data year, else forward), so the window moves but still has data.

A variant only counts if it runs through the executor (guardrail + read-only DB) and its
result differs from the golden result under the eval's execution-match rules, so it is a
*wrong answer*, not just different SQL. Variants the guardrail blocks (e.g. a cross
product over the scan limit) are counted separately: they never reach the validator.

Each surviving variant and each unmodified golden query then goes through
``Validator.validate_detailed`` with the real model (back-translation + an independent
second query), with the result already computed. A query is **flagged** when
``suspicion_reasons`` is non-empty (the validator's own verdict); we also report the
pipeline's ``low_confidence`` decision (confidence below the M7 threshold).

* detection rate = flagged variants / variants validated
* false-alarm rate = flagged golden queries / golden queries validated
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from app.api import _scan_failed
from app.confidence import is_low, score
from app.executor import Executor
from app.schema import Schema
from app.validator import Validator, suspicion_reasons
from eval.compare import compare, is_percent_case, jsonable, order_matters

MUTATIONS = ("wrong_table", "wrong_aggregation", "dropped_join_condition", "wrong_date_range")
DIALECT = "duckdb"
MAX_CANDIDATES = 40


# ---------------------------------------------------------------------------
# mutations (each yields candidate SQL strings, best first)
# ---------------------------------------------------------------------------
def _parse(sql: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, dialect=DIALECT)
    except Exception:  # noqa: BLE001
        return None


def _outer_select(tree: exp.Expression) -> exp.Select | None:
    if isinstance(tree, exp.Select):
        return tree
    return tree.find(exp.Select)


def _from_table(sel: exp.Select) -> exp.Table | None:
    frm = sel.args.get("from_") or sel.args.get("from")
    node = frm.this if frm is not None else None
    return node if isinstance(node, exp.Table) else None


def wrong_table(sql: str, schema: Schema) -> Iterator[str]:
    tree = _parse(sql)
    if tree is None:
        return
    names = set(schema.table_names())
    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    n = len(list(tree.find_all(exp.Table)))
    for i in range(n):
        original = list(tree.find_all(exp.Table))[i]
        if original.name not in names or original.name in ctes:
            continue
        for other in sorted(names - {original.name}):
            t2 = tree.copy()
            tbl = list(t2.find_all(exp.Table))[i]
            alias = tbl.alias
            tbl.set("this", exp.to_identifier(other))
            if not alias:  # keep "customers.x" references pointing at the swapped table
                tbl.set("alias", exp.TableAlias(this=exp.to_identifier(original.name)))
            yield t2.sql(DIALECT)


_AGG_SWAP: dict[type, type] = {exp.Sum: exp.Avg, exp.Avg: exp.Sum, exp.Max: exp.Min,
                               exp.Min: exp.Max}


def _fk_columns(schema: Schema, table: str) -> list[str]:
    t = schema.table(table) if hasattr(schema, "table") else None
    if t is None:
        t = next((x for x in schema.tables if x.name == table), None)
    if t is None:
        return []
    cols = [c.name for c in t.columns]
    return [c for c in cols[1:] if c.endswith("_id")]


def wrong_aggregation(sql: str, schema: Schema) -> Iterator[str]:
    tree = _parse(sql)
    if tree is None:
        return
    aggs = list(tree.find_all(exp.Sum, exp.Avg, exp.Max, exp.Min, exp.Count))
    # prefer a swappable SUM/AVG/MIN/MAX over a COUNT
    aggs.sort(key=lambda a: isinstance(a, exp.Count))
    for i, agg in enumerate(aggs):
        t2 = tree.copy()
        node = list(t2.find_all(exp.Sum, exp.Avg, exp.Max, exp.Min, exp.Count))
        node.sort(key=lambda a: isinstance(a, exp.Count))
        target = node[i]
        if type(target) in _AGG_SWAP:
            target.replace(_AGG_SWAP[type(target)](this=target.this.copy()))
            yield t2.sql(DIALECT)
        elif isinstance(target, exp.Count):
            arg = target.this
            if isinstance(arg, exp.Distinct):
                inner = arg.expressions[0].copy() if arg.expressions else exp.Star()
                target.replace(exp.Count(this=inner))
                yield t2.sql(DIALECT)
            elif isinstance(arg, exp.Star) or arg is None:
                sel = _outer_select(t2)
                tbl = _from_table(sel) if sel is not None else None
                if tbl is None:
                    continue
                for fk in _fk_columns(schema, tbl.name):
                    t3 = t2.copy()
                    n3 = list(t3.find_all(exp.Sum, exp.Avg, exp.Max, exp.Min, exp.Count))
                    n3.sort(key=lambda a: isinstance(a, exp.Count))
                    col = exp.column(fk, table=tbl.alias_or_name)
                    n3[i].replace(exp.Count(this=exp.Distinct(expressions=[col])))
                    yield t3.sql(DIALECT)


def _conjuncts(e: exp.Expression) -> list[exp.Expression]:
    if isinstance(e, exp.And):
        return _conjuncts(e.this) + _conjuncts(e.expression)
    if isinstance(e, exp.Paren):
        return _conjuncts(e.this)
    return [e]


def _is_key_equality(e: exp.Expression) -> bool:
    return isinstance(e, exp.EQ) and isinstance(e.this, exp.Column) \
        and isinstance(e.expression, exp.Column)


def dropped_join_condition(sql: str, schema: Schema) -> Iterator[str]:
    tree = _parse(sql)
    if tree is None:
        return
    n_joins = len([j for j in tree.find_all(exp.Join)
                   if j.args.get("on") is not None or j.args.get("using")])
    for i in range(n_joins):
        t2 = tree.copy()
        joins = [j for j in t2.find_all(exp.Join)
                 if j.args.get("on") is not None or j.args.get("using")]
        j = joins[i]
        on = j.args.get("on")
        rest = [c for c in _conjuncts(on) if not _is_key_equality(c)] if on is not None else []
        if on is not None and len(rest) == len(_conjuncts(on)):
            continue  # no key equality to drop
        j.set("using", None)
        if rest:
            j.set("on", exp.and_(*[c.copy() for c in rest]))
        else:
            j.set("on", None)
            j.set("side", None)
            j.set("kind", "CROSS")
        yield t2.sql(DIALECT)


_YEAR = re.compile(r"(?<![\w.])(20[0-9]{2})(?![\w.])")


def wrong_date_range(sql: str, schema: Schema, *, last_year: int = 2025) -> Iterator[str]:
    years = {int(y) for y in _YEAR.findall(sql)}
    if not years:
        return
    delta = -1 if last_year in years else 1
    yield _YEAR.sub(lambda m: str(int(m.group(1)) + delta), sql)
    yield _YEAR.sub(lambda m: str(int(m.group(1)) - delta), sql)


MUTATORS: dict[str, Callable[..., Iterator[str]]] = {
    "wrong_table": wrong_table,
    "wrong_aggregation": wrong_aggregation,
    "dropped_join_condition": dropped_join_condition,
    "wrong_date_range": wrong_date_range,
}


# ---------------------------------------------------------------------------
# picking a variant that is really wrong
# ---------------------------------------------------------------------------
def _norm(sql: str) -> str:
    return " ".join(sql.lower().split()).rstrip(";")


def pick_variant(case: dict, kind: str, schema: Schema, ex: Executor,
                 golden_rows: list[list[Any]], *, last_year: int = 2025) -> dict[str, Any]:
    """First candidate of ``kind`` that runs and gives a different answer."""
    kw = {"last_year": last_year} if kind == "wrong_date_range" else {}
    ordered = order_matters(case["question"], case["sql"])
    percent = is_percent_case(case["question"])
    blocked: list[str] = []
    tried = 0
    for cand in MUTATORS[kind](case["sql"], schema, **kw):
        if _norm(cand) == _norm(case["sql"]):
            continue
        tried += 1
        if tried > MAX_CANDIDATES:
            break
        run = ex.run(cand, question=case["question"])
        if not run.guardrail.allowed:
            if all(_scan_failed(v) for v in run.guardrail.violations):
                continue  # the database rejected it (unknown column after a swap, ...)
            rules = sorted({v.rule for v in run.guardrail.violations})
            blocked.append(f"{cand}  [{', '.join(rules)}]")
            continue
        if run.result is None:
            continue  # does not run (unknown column after a table swap, ...)
        strict, lenient = compare(golden_rows, run.result.rows, ordered=ordered,
                                  percent=percent)
        if strict or lenient:
            continue  # same answer: not a hallucination
        return {"status": "ok", "sql": cand, "result": run.result}
    if blocked:
        return {"status": "blocked_by_guardrail", "sql": blocked[0].split("  [")[0],
                "detail": blocked[0]}
    return {"status": "not_applicable"}


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def _judge(validator: Validator, question: str, sql: str, result: Any) -> dict[str, Any]:
    try:
        outcome = validator.validate_detailed(question, sql, result)
    except Exception as e:  # noqa: BLE001  (API errors: record, keep going)
        return {"error": f"{type(e).__name__}: {e}"}
    report = outcome.report
    reasons = suspicion_reasons(report, validator.thresholds)
    conf = score(report, thresholds=validator.thresholds)
    return {
        "flagged": bool(reasons),
        "low_confidence": is_low(conf),
        "confidence": conf.overall,
        "signals": sorted({r.split(":", 1)[0] for r in reasons}),
        "reasons": reasons,
        "backtranslation": report.backtranslated_question,
        "backtranslation_score": report.backtranslation_score,
        "multiquery_agree": report.multiquery_agree,
        "alt_sql": report.alt_sql,
    }


def run(cases: list[dict], validator: Validator, ex: Executor, *, split_of: Callable[[str], str],
        last_year: int = 2025, log: Callable[[str], None] = print,
        after_each: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Make variants for every case with SQL, validate them and the originals."""
    schema = validator.schema
    records: list[dict[str, Any]] = []
    for case in cases:
        if not case.get("sql"):
            continue
        ref = ex.run(case["sql"], question=case["question"])
        if ref.result is None:
            log(f"  {case['id']}: golden SQL did not run, skipped")
            continue
        base = {"case_id": case["id"], "category": case["category"],
                "split": split_of(case["category"]), "question": case["question"]}
        control = _judge(validator, case["question"], case["sql"], ref.result)
        if after_each is not None:
            after_each(case["id"])
        records.append({**base, "kind": "original", "sql": case["sql"], **control})
        log(f"  {case['id']:<14} original              "
            f"{'FLAGGED' if control.get('flagged') else 'clean'}")
        for kind in MUTATIONS:
            v = pick_variant(case, kind, schema, ex, ref.result.rows, last_year=last_year)
            rec: dict[str, Any] = {**base, "kind": kind, "variant_status": v["status"]}
            if v["status"] == "ok":
                rec["sql"] = v["sql"]
                rec["result_head"] = [jsonable(r) for r in v["result"].rows[:3]]
                rec.update(_judge(validator, case["question"], v["sql"], v["result"]))
                log(f"  {case['id']:<14} {kind:<22}"
                    f"{'FLAGGED' if rec.get('flagged') else 'missed'}")
            elif v["status"] == "blocked_by_guardrail":
                rec["sql"] = v["sql"]
                rec["detail"] = v["detail"]
            records.append(rec)
            if after_each is not None:
                after_each(case["id"])
    return {"records": records, "summary": summarize(records)}


def _rate(n: int, d: int) -> dict[str, Any]:
    return {"n": n, "of": d, "rate": round(n / d, 4) if d else None}


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    judged = [r for r in records if "flagged" in r]
    originals = [r for r in judged if r["kind"] == "original"]
    variants = [r for r in judged if r["kind"] != "original"]
    out: dict[str, Any] = {
        "detection": _rate(sum(r["flagged"] for r in variants), len(variants)),
        "false_alarm": _rate(sum(r["flagged"] for r in originals), len(originals)),
        "detection_low_confidence": _rate(sum(r["low_confidence"] for r in variants),
                                          len(variants)),
        "false_alarm_low_confidence": _rate(sum(r["low_confidence"] for r in originals),
                                            len(originals)),
        "validator_errors": sum("error" in r for r in records),
        "by_kind": {}, "by_split": {}, "signals": {},
    }
    for kind in MUTATIONS:
        rs = [r for r in records if r["kind"] == kind]
        js = [r for r in rs if "flagged" in r]
        out["by_kind"][kind] = {
            "made": len(js),
            "blocked_by_guardrail": sum(r.get("variant_status") == "blocked_by_guardrail"
                                        for r in rs),
            "not_applicable": sum(r.get("variant_status") == "not_applicable" for r in rs),
            "detection": _rate(sum(r["flagged"] for r in js), len(js)),
            "detection_low_confidence": _rate(sum(r["low_confidence"] for r in js), len(js)),
        }
    for split in sorted({r["split"] for r in judged}):
        vs = [r for r in variants if r["split"] == split]
        os_ = [r for r in originals if r["split"] == split]
        out["by_split"][split] = {
            "detection": _rate(sum(r["flagged"] for r in vs), len(vs)),
            "false_alarm": _rate(sum(r["flagged"] for r in os_), len(os_)),
        }
    for group, rs in (("variants", variants), ("originals", originals)):
        counts: dict[str, int] = {}
        for r in rs:
            for s in r["signals"]:
                counts[s] = counts.get(s, 0) + 1
        out["signals"][group] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return out


def main(argv: list[str] | None = None) -> int:
    from eval import run_eval

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--out", type=Path, help="write records + summary as JSON")
    args = ap.parse_args(argv)
    env = run_eval.setup(provider=None, model=None, seed=run_eval.DEFAULT_SEED)
    cases = [c for c in env.cases if c.get("sql")]
    if args.ids:
        cases = [c for c in cases if c["id"] in set(args.ids)]
    try:
        h = run(cases, env.pipeline.validator, env.pipeline.executor,
                split_of=run_eval.split_of)
    finally:
        env.pipeline.close()
    print(json.dumps(h["summary"], indent=2))
    print(f"usage: {env.meter.snapshot().as_dict(env.prices)}")
    if args.out:
        args.out.write_text(json.dumps(h, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
