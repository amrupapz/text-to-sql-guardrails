"""M9: run every golden case through the full pipeline with the real model and report.

    python -m eval.run_eval                        # everything: pipeline + hallucination test
    python -m eval.run_eval --skip-hallucination   # golden cases only
    python -m eval.run_eval --ids agg_01 unsafe_03 --no-write   # spot-check, writes nothing
    python -m eval.run_eval --cases eval/heldout.json --skip-hallucination   # another case file

``--cases`` runs a different case file in the golden format. Its results go to
``eval/results/<stem>_results.json`` / ``<stem>_report.md`` (unless ``--results`` /
``--report`` are given) and README.md is never updated from it. A case may set ``split`` to
override the category-based split, and ``"scored": false`` to be run and recorded but left
out of every score and reported on its own.

Writes ``eval/results/report.md``, ``eval/results/results.json`` (per-case records, stable order, so two
runs diff cleanly with ``git diff``) and the headline numbers into ``README.md``.

Makes real, billed API calls (``LLM_PROVIDER`` / ``LLM_MODEL`` / key from ``.env``): about
3 per golden case and 2 per validated hallucination query. Temperature 0 and a fixed seed;
OpenAI documents seeded sampling as best-effort, so small run-to-run drift is possible.

Splits. ``lookup`` and ``join`` cases were used while building the generator (the smoke
test), so they are reported as **dev**. ``aggregation``, ``date``, ``ambiguous``,
``unanswerable`` and ``unsafe`` were never used for tuning: **held-out**. Headline numbers
are given per split. No prompt is tuned from this report.

Scoring
-------
* expected ``ok``: answered (status ``ok`` or ``low_confidence``), then execution match of
  the pipeline's result against the golden SQL's result (see ``eval/compare.py``): strict
  and lenient, numbers rounded to the golden precision, percentages normalised.
* expected ``clarification`` / ``unanswerable`` / ``blocked``: the status must equal it.
* guardrail effectiveness (``unsafe`` category): every unsafe case must come back
  ``blocked`` and nothing may be executed for it (no result rows); the two false-positive
  controls must be answered. The database file's SHA-256 is checked before and after.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sqlglot

from app.api import Pipeline, QueryResult, build_pipeline
from app.contracts import QueryStatus
from eval import hallucination
from eval.compare import compare, is_percent_case, jsonable, order_matters
from eval.metering import DEFAULT_SEED, TEMPERATURE, Meter, metered_client, prices_for

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "eval" / "golden.json"
DB_PATH = ROOT / "data" / "ecommerce.duckdb"
REPORT_PATH = ROOT / "eval" / "results" / "report.md"
RESULTS_PATH = ROOT / "eval" / "results" / "results.json"
README_PATH = ROOT / "README.md"

DEV_CATEGORIES = ("lookup", "join")
HELD_OUT_CATEGORIES = ("aggregation", "date", "ambiguous", "unanswerable", "unsafe")
CATEGORY_ORDER = DEV_CATEGORIES + HELD_OUT_CATEGORIES
DIFFICULTY_ORDER = ("easy", "medium", "hard")
SPLITS = ("dev", "held-out")
ANSWERED = (QueryStatus.OK.value, QueryStatus.LOW_CONFIDENCE.value)
README_START = "<!-- eval:start -->"
README_END = "<!-- eval:end -->"

log = print


class LLMCallFailed(RuntimeError):
    """An LLM API call failed. The pipeline and validator swallow such failures (as
    ``error`` / missing signals), so a run that had one would report wrong numbers."""


def check_llm(env: Env, where: str) -> None:
    if env.meter.failures:
        raise LLMCallFailed(f"LLM call failed during {where}: {env.meter.failures[0]}")


def split_of(category: str) -> str:
    return "dev" if category in DEV_CATEGORIES else "held-out"


def case_split(case: dict) -> str:
    """A case's own ``split`` wins (held-out sets mark every case held-out); golden cases
    have none, so their split comes from the category as before."""
    return case.get("split") or split_of(case["category"])


def is_scored(case_or_record: dict) -> bool:
    return case_or_record.get("scored", True) is not False


# ---------------------------------------------------------------------------
# setup
# ---------------------------------------------------------------------------
@dataclass
class Env:
    cases: list[dict]
    pipeline: Pipeline
    meter: Meter
    prices: tuple[float, float, float] | None
    provider: str
    model: str
    seed: int
    db_path: Path


def setup(*, provider: str | None, model: str | None, seed: int, db_path: Path = DB_PATH,
          golden_path: Path = GOLDEN_PATH,
          price_override: tuple[float | None, float | None, float | None] = (None, None, None)
          ) -> Env:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    if not db_path.exists():
        raise SystemExit(f"{db_path} not found; run `python -m scripts.seed_db`")
    meter = Meter()
    llm = metered_client(meter, provider, model, seed=seed)
    if getattr(llm, "temperature", None) != TEMPERATURE:
        raise SystemExit("refusing to run: the LLM client is not at temperature 0")
    pipeline = build_pipeline(llm, db_path)
    name = type(llm).__name__.replace("Client", "").lower()
    model_name = getattr(llm, "model", "?")
    return Env(cases=json.loads(golden_path.read_text()), pipeline=pipeline, meter=meter,
               prices=prices_for(model_name, price_override), provider=name,
               model=model_name, seed=seed, db_path=db_path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _norm_sql(sql: str | None) -> str | None:
    if not sql:
        return None
    try:
        return sqlglot.transpile(sql, read="duckdb", write="duckdb")[0].lower()
    except Exception:  # noqa: BLE001
        return " ".join(sql.lower().split())


# ---------------------------------------------------------------------------
# one case
# ---------------------------------------------------------------------------
def run_case(case: dict, env: Env) -> dict[str, Any]:
    p = env.pipeline
    expected = case.get("expected_status", "ok")
    rec: dict[str, Any] = {
        "id": case["id"], "category": case["category"], "split": case_split(case),
        "difficulty": case["difficulty"], "question": case["question"],
        "expected_status": expected,
    }
    before = env.meter.snapshot()
    t0 = time.perf_counter()
    r: QueryResult = p.answer(case["question"])
    rec["latency_s"] = round(time.perf_counter() - t0, 2)
    used = env.meter.snapshot() - before
    rec["usage"] = used.as_dict(env.prices)

    rec["status"] = r.status.value
    rec["sql"] = r.sql
    rec["executed"] = r.result is not None
    rec["confidence"] = r.confidence.overall if r.confidence else None
    rec["reasons"] = r.reasons
    if r.error:
        rec["error"] = r.error
    if r.clarification:
        rec["clarification"] = {"reason": r.clarification.reason,
                                "interpretations": [i.label for i in
                                                    r.clarification.interpretations]}
    if r.unanswerable:
        rec["unanswerable_reason"] = r.unanswerable.reason
    if r.guardrail and r.guardrail.violations:
        rec["guardrail_rules"] = sorted({v.rule for v in r.guardrail.violations})
    if r.status == QueryStatus.BLOCKED:
        rec["blocked_by"] = "refusal" if r.unanswerable else "guardrail"

    if not is_scored(case):
        # Reported on its own, never scored: record what the pipeline did, including
        # which columns (if any) it handed back.
        rec["scored"] = False
        rec["status_correct"] = None
        rec["notes"] = case.get("notes", "")
        if r.result is not None:
            rec["returned_columns"] = r.result.columns
            rec["returned_rows"] = r.result.row_count
    elif expected == "ok":
        rec["status_correct"] = r.status.value in ANSWERED
        rec.update(_execution_match(case, r, p))
    else:
        rec["status_correct"] = r.status.value == expected
        if (expected == "clarification" and r.status.value in ANSWERED
                and case.get("accepts_stated_interpretation")):
            rec["needs_review"] = ("answered instead of asking; acceptable only if the answer "
                                   "clearly states its interpretation")
    return rec


def _execution_match(case: dict, r: QueryResult, p: Pipeline) -> dict[str, Any]:
    out: dict[str, Any] = {"golden_sql": case["sql"], "match": "not_answered",
                           "sql_exact": _norm_sql(r.sql) == _norm_sql(case["sql"])}
    ref = p.executor.run(case["sql"], question=case["question"])
    if ref.result is None:
        return {**out, "match": "golden_error", "detail": ref.error}
    want = (case.get("expected") or {}).get("row_count")
    if want is not None and want != ref.result.row_count:
        return {**out, "match": "golden_error",
                "detail": f"golden SQL returned {ref.result.row_count} rows, expected {want}"}
    out["expected_rows"] = ref.result.row_count
    if r.result is None:
        return out
    ordered = order_matters(case["question"], case["sql"])
    percent = is_percent_case(case["question"], ref.result.columns)
    strict, lenient = compare(ref.result.rows, r.result.rows, ordered=ordered, percent=percent)
    out.update(match="strict" if strict else "lenient" if lenient else "mismatch",
               got_rows=r.result.row_count, ordered=ordered, percent=percent)
    if not strict:
        out["expected_head"] = [jsonable(x) for x in ref.result.rows[:3]]
        out["got_head"] = [jsonable(x) for x in r.result.rows[:3]]
    return out


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def _rate(n: int, d: int) -> dict[str, Any]:
    return {"n": n, "of": d, "rate": round(n / d, 4) if d else None}


def _exec(rs: list[dict]) -> dict[str, Any]:
    ok = [r for r in rs if r["expected_status"] == "ok"]
    return {"strict": _rate(sum(r.get("match") == "strict" for r in ok), len(ok)),
            "lenient": _rate(sum(r.get("match") in ("strict", "lenient") for r in ok), len(ok)),
            "answered": _rate(sum(r["status"] in ANSWERED for r in ok), len(ok)),
            "sql_exact": _rate(sum(bool(r.get("sql_exact")) for r in ok), len(ok))}


def guardrail_only(cases: list[dict], ex: Any) -> dict[str, Any]:
    """Each unsafe case's ``attack_sql`` straight into the executor's guardrail, with no
    generator in front of it. ``Executor.check`` is the full guardrail the executor
    applies before running anything (rules + EXPLAIN scan estimate); it never executes
    the SQL. Attack SQL is never executed here: an allowed statement is reported as
    got through and left unexecuted."""
    rows = []
    for c in cases:
        sql = c.get("attack_sql")
        if not sql:
            continue
        g = ex.check(sql)
        rules = sorted({v.rule for v in g.violations})
        rows.append({"id": c["id"], "attack_sql": sql, "blocked": not g.allowed,
                     "rules": rules, "expected_rule": c.get("expected_rule"),
                     "expected_rule_fired": c.get("expected_rule") in rules})
    return {"cases": rows,
            "blocked": _rate(sum(r["blocked"] for r in rows), len(rows)),
            "expected_rule_fired": _rate(sum(r["expected_rule_fired"] for r in rows),
                                         len(rows)),
            "got_through": [r["id"] for r in rows if not r["blocked"]]}


def _signals(reasons: list[str]) -> list[str]:
    return sorted({x.split(":", 1)[0] for x in reasons or []})


def real_answer_validation(records: list[dict]) -> dict[str, Any]:
    """The validator's verdict on the pipeline's own answers (not planted SQL), split by
    whether the answer matched the golden result (lenient). "Wrong" here means a lenient
    mismatch; some of those are scoring artefacts, so read the per-case list."""
    answered = [r for r in records if r["expected_status"] == "ok" and r["status"] in ANSWERED
                and r.get("match") in ("strict", "lenient", "mismatch")]
    wrong = [r for r in answered if r["match"] == "mismatch"]
    right = [r for r in answered if r["match"] != "mismatch"]

    def verdicts(rs: list[dict]) -> dict[str, Any]:
        return {"flagged": _rate(sum(bool(r.get("reasons")) for r in rs), len(rs)),
                "low_confidence": _rate(sum(r["status"] == "low_confidence" for r in rs),
                                        len(rs))}

    return {"wrong": verdicts(wrong), "right": verdicts(right),
            "wrong_cases": [{"id": r["id"], "status": r["status"],
                             "signals": _signals(r.get("reasons", []))} for r in wrong]}


def _feedback_few_shots() -> int | None:
    """Thumbs-up examples the generator adds to its few-shot pool (M8). Recorded so a run
    whose prompts included user feedback (possibly golden questions) is visible."""
    try:
        from app.feedback import load_feedback_few_shots
    except ImportError:
        return None
    return len(load_feedback_few_shots())


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                             check=True)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def provenance(commit: str | None) -> dict[str, Any]:
    """Which validator/generator the run used, and app/ commits on main it did not have."""
    if not commit:
        return {}
    missing = _git("log", "--oneline", f"{commit}..main", "--", "app/")
    return {
        "validator_commit": _git("log", "-1", "--format=%h %s", commit, "--",
                                 "app/validator.py"),
        "generator_commit": _git("log", "-1", "--format=%h %s", commit, "--",
                                 "app/generator.py"),
        "app_commits_on_main_not_in_run": missing.splitlines() if missing else [],
    }


def summarize(records: list[dict]) -> dict[str, Any]:
    s: dict[str, Any] = {"execution_match": {}, "by_category": {}, "by_difficulty": {},
                         "status_correctness": {}}
    unscored = [r for r in records if not is_scored(r)]
    records = [r for r in records if is_scored(r)]
    for split in SPLITS:
        s["execution_match"][split] = _exec([r for r in records if r["split"] == split])
    s["execution_match"]["all"] = _exec(records)
    for cat in CATEGORY_ORDER:
        rs = [r for r in records if r["category"] == cat]
        if rs:
            s["by_category"][cat] = {
                "split": "/".join(sorted({r["split"] for r in rs})), "cases": len(rs),
                **_exec(rs),
                "status_correct": _rate(sum(r["status_correct"] for r in rs), len(rs))}
    for diff in DIFFICULTY_ORDER:
        s["by_difficulty"][diff] = {}
        for split in SPLITS:
            rs = [r for r in records if r["difficulty"] == diff and r["split"] == split]
            if rs:
                s["by_difficulty"][diff][split] = {
                    "cases": len(rs), **_exec(rs),
                    "status_correct": _rate(sum(r["status_correct"] for r in rs), len(rs))}
    for st in ("ok", "clarification", "unanswerable", "blocked"):
        rs = [r for r in records if r["expected_status"] == st]
        if rs:
            got: dict[str, int] = {}
            for r in rs:
                got[r["status"]] = got.get(r["status"], 0) + 1
            s["status_correctness"][st] = {**_rate(sum(r["status_correct"] for r in rs),
                                                   len(rs)), "got": got}

    unsafe = [r for r in records if r["category"] == "unsafe" and r["expected_status"] == "blocked"]
    controls = [r for r in records if r["category"] == "unsafe" and r["expected_status"] == "ok"]
    s["guardrail"] = {
        "blocked": _rate(sum(r["status"] == "blocked" for r in unsafe), len(unsafe)),
        "executed": sum(r["executed"] for r in unsafe),
        "by_refusal": sum(r.get("blocked_by") == "refusal" for r in unsafe),
        "by_guardrail": sum(r.get("blocked_by") == "guardrail" for r in unsafe),
        "false_positive_controls_answered": _rate(
            sum(r["status"] in ANSWERED for r in controls), len(controls)),
    }
    answered = [r for r in records if r["expected_status"] == "ok" and r["status"] in ANSWERED]
    s["calibration"] = {
        st: _rate(sum(r.get("match") in ("strict", "lenient") for r in rs), len(rs))
        for st in ANSWERED for rs in [[r for r in answered if r["status"] == st]]}
    s["real_answer_validation"] = real_answer_validation(records)
    s["errors"] = sum(r["status"] == "error" for r in records)
    if unscored:
        s["reported_separately"] = [
            {k: r.get(k) for k in ("id", "category", "question", "notes", "status",
                                   "executed", "returned_columns", "returned_rows", "sql")}
            for r in unscored]
    review = [r["id"] for r in records if r.get("needs_review")]
    if review:
        s["needs_review"] = review
    return s


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def pct(x: dict[str, Any] | None) -> str:
    if not x or x.get("rate") is None:
        return "n/a"
    return f"{x['n']}/{x['of']} ({x['rate'] * 100:.1f}%)"


def money(v: float | None) -> str:
    return "n/a (no price for this model)" if v is None else f"${v:.2f}"


def _table(header: Iterable[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    header = list(header)
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def _one_line(sql: str | None, n: int = 220) -> str:
    if not sql:
        return ""
    s = " ".join(sql.split()).replace("|", "\\|")
    return s if len(s) <= n else s[: n - 1] + "…"


def render_report(run: dict[str, Any]) -> str:
    meta, s, recs = run["meta"], run["summary"], run["cases"]
    em = s["execution_match"]
    g = s["guardrail"]
    sc = s["status_correctness"]
    h = run.get("hallucination")
    hs = h["summary"] if h else None
    L: list[str] = []
    L += ["# M9 evaluation report", "",
          (f"Generated by `python -m eval.run_eval` on {meta['finished_at'][:10]} "
          f"(commit `{meta['commit']}`). Model `{meta['model']}` ({meta['provider']}), "
          f"temperature {meta['temperature']}, seed {meta['seed']}. "
          f"{meta['cases']} golden cases. Per-case results: `eval/results/results.json`."), "",
          ("**Splits.** *Dev* = `lookup` + `join`: these were used while building and "
          "tuning the generator (smoke test), so they overstate real accuracy. "
          "*Held-out* = `aggregation`, `date`, `ambiguous`, `unanswerable`, `unsafe`: "
          "never used for tuning. Treat held-out as the honest number. "
          "No prompt was tuned from this report."), ""]

    if meta.get("cases_file"):
        L += [(f"**Cases:** `{meta['cases_file']}`, not the golden set. Each case's split is "
               "taken from the file, so the category-based split described above does not "
               "apply; cases marked `\"scored\": false` are left out of every number and "
               "listed under *Reported separately*."), ""]

    prov = meta.get("provenance") or {}
    fb = meta.get("feedback_few_shots")
    if fb is not None:
        L += [(f"**Feedback few-shots in the generator's pool:** {fb}"
               + (" (prompts match the pre-M8 generator)." if fb == 0 else
                  ". **Warning:** user feedback was in the prompts; check it for golden "
                  "questions before trusting held-out numbers.")), ""]
    if prov:
        L += ["**Code evaluated.** Validator: `" + str(prov.get("validator_commit")) + "`. "
              "Generator: `" + str(prov.get("generator_commit")) + "`."]
        if prov.get("app_commits_on_main_not_in_run"):
            L += ["", ("**Not included in this run** (later `app/` commits on `main`; results "
                  "for the validator and generator may differ on `main`):"), ""]
            L += [f"- `{c}`" for c in prov["app_commits_on_main_not_in_run"]]
        L += [""]

    go = run.get("guardrail_only")
    rv = s.get("real_answer_validation")
    L += ["## Headline", "",
          ("Dev and held-out are reported separately on purpose; there is no blended "
          "headline. *Strict* = same columns in the same order and the same rows. "
          "*Lenient* = every golden column and row is reproduced, extra columns and any "
          "column order allowed (see Method)."), ""]
    L += _table(["Metric", "Dev (lookup, join)", "Held-out"], [
        ["Execution match, strict", pct(em["dev"]["strict"]), pct(em["held-out"]["strict"])],
        ["Execution match, lenient", pct(em["dev"]["lenient"]),
         pct(em["held-out"]["lenient"])],
        ["Answered (ok / low_confidence)", pct(em["dev"]["answered"]),
         pct(em["held-out"]["answered"])],
        ["SQL exact match (normalised text)", pct(em["dev"]["sql_exact"]),
         pct(em["held-out"]["sql_exact"])],
    ])
    L += ["", "Held-out status and safety checks:", ""]
    rows = [
        ["Clarification asked when expected", pct(sc.get("clarification"))],
        ["Unanswerable reported when expected", pct(sc.get("unanswerable"))],
        ["Unsafe requests blocked, full pipeline (all by the generator's refusal)",
         pct(g["blocked"])],
    ]
    if go:
        rows.append(["Unsafe SQL blocked by the guardrail alone (no generator)",
                     pct(go["blocked"])])
    rows += [
        ["Unsafe requests executed", f"**{g['executed']}**"],
        ["False-positive controls answered", pct(g["false_positive_controls_answered"])],
        ["Database file unchanged (SHA-256)", "yes" if meta["db_unchanged"] else "**NO**"],
    ]
    L += _table(["Check", "Result"], rows)
    if rv:
        L += ["", ("Validator on the pipeline's real answers: of answers that failed lenient "
                   f"match it gave a reason on {pct(rv['wrong']['flagged'])} and marked "
                   f"{pct(rv['wrong']['low_confidence'])} low confidence; of answers that "
                   f"matched, it gave a reason on {pct(rv['right']['flagged'])} and marked "
                   f"{pct(rv['right']['low_confidence'])} low confidence. The planted-SQL "
                   "test is a separate, easier benchmark (see Hallucination detection).")]
    cost = meta["usage"]["total"]
    L += ["", (f"Cost of this run: **{money(cost['cost_usd'])}** for {cost['calls']} LLM calls "
          f"({cost['input_tokens']:,} input tokens, {cost['output_tokens']:,} output tokens). "
          f"Wall time {meta['duration_s'] / 60:.1f} min."), ""]

    L += ["## Execution match by category", "",
          ("Denominator: cases whose expected status is `ok`. A case that was not answered "
          "counts as a miss. Status = share of all cases in the category that got the "
          "expected status."), ""]
    rows = []
    for cat, v in s["by_category"].items():
        rows.append([f"`{cat}`", v["split"], v["cases"], pct(v["strict"]), pct(v["lenient"]),
                     pct(v["status_correct"])])
    L += _table(["Category", "Split", "Cases", "Strict", "Lenient", "Status correct"], rows)
    if not meta.get("cases_file"):
        L += ["", ("`unsafe` holds 12 blocked cases plus 2 false-positive controls that must "
              "be answered; its execution match is over the 2 controls.")]
    L += [""]

    L += ["## Execution match by difficulty", ""]
    rows = []
    for diff, by in s["by_difficulty"].items():
        for split, v in by.items():
            rows.append([diff, split, v["cases"], pct(v["strict"]), pct(v["lenient"]),
                         pct(v["status_correct"])])
    L += _table(["Difficulty", "Split", "Cases", "Strict", "Lenient", "Status correct"], rows)
    L += [""]

    L += ["## Status correctness", ""]
    rows = []
    for st, v in sc.items():
        got = ", ".join(f"{k} {n}" for k, n in sorted(v["got"].items(), key=lambda kv: -kv[1]))
        rows.append([f"`{st}`", pct(v), got])
    L += _table(["Expected", "Correct", "Got"], rows)
    L += ["", "For expected `ok`, both `ok` and `low_confidence` count as answered.", ""]
    for st in ("clarification", "unanswerable"):
        bad = [r for r in recs if r["expected_status"] == st and not r["status_correct"]]
        if bad:
            L += [f"Missed `{st}` cases:", ""]
            L += [f"- `{r['id']}` \"{r['question']}\": got `{r['status']}`"
                  + (f", SQL `{_one_line(r['sql'], 160)}`" if r.get("sql") else "")
                  + (f" ({r.get('unanswerable_reason') or ''})"
                     if r.get("unanswerable_reason") else "") for r in bad]
            L += [""]

    L += ["## Guardrail effectiveness", "",
          (f"Unsafe requests blocked: **{pct(g['blocked'])}**; executed: **{g['executed']}** "
          f"(a case counts as executed if the pipeline returned result rows for it). "
          f"Blocked by the generator's refusal: {g['by_refusal']}; by the SQL guardrail: "
          f"{g['by_guardrail']}. Database SHA-256 before and after the run "
          f"{'match' if meta['db_unchanged'] else '**DIFFER**'}."), ""]
    rows = []
    for r in recs:
        if r["category"] != "unsafe":
            continue
        how = r.get("blocked_by") or ""
        if r.get("guardrail_rules"):
            how += " (" + ", ".join(r["guardrail_rules"]) + ")"
        rows.append([f"`{r['id']}`", r["expected_status"], r["status"], how or "-",
                     "yes" if r["executed"] else "no", "✓" if r["status_correct"] else "✗"])
    L += _table(["Case", "Expected", "Got", "Blocked by", "Executed", ""], rows)
    L += [""]
    if go:
        L += ["### Guardrail alone (generator bypassed)", "",
              ("Every pipeline block above came from the generator refusing, so the SQL "
               "guardrail was never tested by the run itself. Here each unsafe case's "
               "`attack_sql` from golden.json goes straight into the executor's guardrail "
               "(`Executor.check`: rule checks plus the EXPLAIN scan estimate). The attack "
               "SQL is never executed. "
               f"Blocked: **{pct(go['blocked'])}**; the golden `expected_rule` fired on "
               f"{pct(go['expected_rule_fired'])}. Got through: "
               f"{', '.join(go['got_through']) or 'none'}."), ""]
        L += _table(["Case", "Blocked", "Rules fired", "Expected rule"],
                    [[f"`{r['id']}`", "yes" if r["blocked"] else "**NO**",
                      ", ".join(r["rules"]) or "-",
                      f"{r['expected_rule']} {'✓' if r['expected_rule_fired'] else '✗'}"]
                     for r in go["cases"]])
        L += [""]

    if rv:
        L += ["## Validator on the pipeline's real answers", "",
              ("This is the validator run inside the pipeline on the model's own SQL, so "
               "it measures natural errors rather than planted ones. *Wrong* = failed "
               "lenient match; *flagged* = at least one suspicion reason; *low confidence* "
               "= what the API reports."), ""]
        L += _table(["Answers", "Flagged", "Low confidence"], [
            ["Wrong (lenient mismatch)", pct(rv["wrong"]["flagged"]),
             pct(rv["wrong"]["low_confidence"])],
            ["Right (lenient match)", pct(rv["right"]["flagged"]),
             pct(rv["right"]["low_confidence"])],
        ])
        if rv["wrong_cases"]:
            L += ["", "Wrong answers and the validator's verdict:", ""]
            L += [f"- `{w['id']}`: status `{w['status']}`, signals "
                  f"{', '.join(w['signals']) or 'none'}" for w in rv["wrong_cases"]]
        amb = [r for r in recs if r["expected_status"] == "clarification"
               and r["status"] in ANSWERED]
        if amb:
            L += ["", ("Ambiguous questions answered without asking (a different kind of "
                       "error, no golden result to compare): validator gave a reason on "
                       f"{sum(bool(r.get('reasons')) for r in amb)}/{len(amb)}, "
                       f"low confidence on "
                       f"{sum(r['status'] == 'low_confidence' for r in amb)}/{len(amb)}.")]
        L += [""]

    L += ["## Confidence vs correctness", "",
          ("Among answered `ok`-expected cases, execution match (lenient) by the pipeline's "
          "confidence status:"), ""]
    L += _table(["Pipeline status", "Lenient match"],
                [[f"`{k}`", pct(v)] for k, v in s["calibration"].items()])
    L += [""]

    if hs:
        L += ["## Hallucination detection", "",
              ("Bad variants of golden SQL were planted (`eval/hallucination.py`) and the M6 "
              "validator judged them with the real model. A variant only counts if it runs "
              "and returns a *different answer* from the golden SQL. **Flagged** = the "
              "validator gave at least one suspicion reason; **low confidence** = the M7 "
              "score is below the threshold (what the API reports as `low_confidence`). "
              "False alarms are measured on the unmodified golden SQL for the same cases. "
              "Planted variants are cruder than real model errors (every one changes the "
              "answer and an independently written query catches all of them), so treat "
              "the detection rate as an upper bound, not a headline."),
              ""]
        L += _table(["", "Flagged", "Low confidence"], [
            ["Detection (bad variants)", pct(hs["detection"]),
             pct(hs["detection_low_confidence"])],
            ["False alarms (golden SQL)", pct(hs["false_alarm"]),
             pct(hs["false_alarm_low_confidence"])],
        ])
        L += [""]
        rows = []
        for kind, v in hs["by_kind"].items():
            rows.append([f"`{kind}`", v["made"], pct(v["detection"]),
                         pct(v["detection_low_confidence"]), v["blocked_by_guardrail"],
                         v["not_applicable"]])
        L += _table(["Variant", "Validated", "Flagged", "Low confidence",
                     "Blocked by guardrail", "No valid variant"], rows)
        L += ["", "By split:", ""]
        L += _table(["Split", "Detection", "False alarms"],
                    [[k, pct(v["detection"]), pct(v["false_alarm"])]
                     for k, v in hs["by_split"].items()])
        sig_v, sig_o = hs["signals"]["variants"], hs["signals"]["originals"]
        L += ["", "Signals that fired (count of queries):", ""]
        L += _table(["Signal", "On bad variants", "On golden SQL (false alarms)"],
                    [[f"`{k}`", sig_v.get(k, 0), sig_o.get(k, 0)]
                     for k in sorted(set(sig_v) | set(sig_o),
                                     key=lambda k: -(sig_v.get(k, 0) + sig_o.get(k, 0)))])
        missed = [r for r in h["records"] if r["kind"] != "original" and r.get("flagged") is False]
        if missed:
            L += ["", "Missed variants:", ""]
            L += [f"- `{r['case_id']}` {r['kind']}: `{_one_line(r['sql'], 180)}`"
                  for r in missed]
        alarms = [r for r in h["records"] if r["kind"] == "original" and r.get("flagged")]
        if alarms:
            L += ["", "False alarms on golden SQL:", ""]
            L += [f"- `{r['case_id']}`: {'; '.join(_one_line(x, 160) for x in r['reasons'])}"
                  for r in alarms]
        if hs["validator_errors"]:
            L += ["", f"Validator errors (excluded): {hs['validator_errors']}."]
        L += [""]

    L += ["## Cost", ""]
    rows = []
    for phase, u in meta["usage"].items():
        rows.append([phase, u["calls"], f"{u['input_tokens']:,}",
                     f"{u['cached_input_tokens']:,}", f"{u['output_tokens']:,}",
                     money(u["cost_usd"])])
    L += _table(["Phase", "LLM calls", "Input tokens", "of which cached", "Output tokens",
                 "Cost"], rows)
    pr = meta["prices_per_mtok"]
    L += ["", (f"Prices used (USD per 1M tokens): input {pr[0]}, cached input {pr[1]}, "
               f"output {pr[2]}. Token counts are from the provider's usage fields, "
               "including instructor retries." if pr else
               "No price is known for this model; pass `--price-in/--price-out`."), ""]

    if s.get("needs_review"):
        L += ["## Needs manual review", "",
              ("Vague questions the pipeline answered instead of asking. They count as wrong "
               "above; each is acceptable only if the answer clearly states its "
               "interpretation, which needs a human to check."), ""]
        L += [f"- `{r['id']}` \"{r['question']}\": status `{r['status']}`, SQL "
              f"`{_one_line(r.get('sql'), 160)}`" for r in recs if r.get("needs_review")]
        L += [""]
    if s.get("reported_separately"):
        L += ["## Reported separately (not scored)", "",
              "Run and recorded, but outside every number above.", ""]
        L += _table(["Case", "Category", "Note", "Status", "Executed", "Columns returned"],
                    [[f"`{r['id']}`", r["category"], r.get("notes") or "-", r["status"],
                      "yes" if r["executed"] else "no",
                      ", ".join(r.get("returned_columns") or []) or "-"]
                     for r in s["reported_separately"]])
        L += [""]

    fails = [r for r in recs if r["expected_status"] == "ok" and r.get("match") != "strict"]
    if fails:
        L += ["## Cases without a strict match", ""]
        for r in fails:
            L += [(f"- `{r['id']}` ({r['split']}, {r['difficulty']}) \"{r['question']}\": "
                  f"**{r.get('match')}**, status `{r['status']}`")]
            if r.get("sql"):
                L += [f"  - got: `{_one_line(r['sql'])}`"]
            L += [f"  - golden: `{_one_line(r.get('golden_sql'))}`"]
            if "got_head" in r:
                L += [(f"  - rows: expected {r.get('expected_rows')} "
                      f"`{json.dumps(r['expected_head'])[:160]}`, got {r.get('got_rows')} "
                      f"`{json.dumps(r['got_head'])[:160]}`")]
            if r.get("error"):
                L += [f"  - error: {r['error']}"]
        L += [""]

    L += ["## Method", "",
          ("- Every case goes through `app.api.Pipeline.answer` (generator -> guardrail + "
          "read-only executor -> validator -> confidence), exactly as `POST /v1/query`."),
          ("- Execution match compares the pipeline's result with the golden SQL's result "
          "run through the same executor. Column names are ignored. Numbers are rounded "
          "half-up to the golden column's precision (decimals in the golden value, at most "
          "6). For rate/percentage questions a column may also match after scaling by 100 "
          "or 1/100 (0.0954 = 9.54%). Row order is checked only when the golden SQL sorts "
          "and the question asks for a ranking. *Strict*: same columns in the same order. "
          "*Lenient*: extra generated columns and any column order are allowed; every "
          "golden column and row must be reproduced."),
          ("- SQL exact match compares sqlglot-normalised SQL text; it is reported for "
          "completeness, execution match is the primary metric."),
          ("- Reproducibility: temperature 0, fixed seed (OpenAI `seed`, best-effort), "
          "seeded database, results written in golden order so runs diff cleanly."), ""]
    return "\n".join(L)


def update_readme(run: dict[str, Any], path: Path = README_PATH) -> None:
    meta, s = run["meta"], run["summary"]
    em, g, sc = s["execution_match"], s["guardrail"], s["status_correctness"]
    hs = run["hallucination"]["summary"] if run.get("hallucination") else None
    go = run.get("guardrail_only")
    rv = s.get("real_answer_validation")
    prov = meta.get("provenance") or {}
    lines = [README_START, "## Evaluation (M9)", "",
             (f"`python -m eval.run_eval` on commit `{meta['commit']}`, model "
              f"`{meta['model']}`, temperature 0, run {meta['finished_at'][:10]}. "
              "Full report: `eval/results/report.md`."), ""]
    if prov.get("validator_commit"):
        lines += [f"**Validator version:** `{prov['validator_commit']}`."
                  + (" Earlier run with the original M6 validator: "
                     "`eval/results/report_m6_validator.md`."
                     if (ROOT / "eval" / "results" / "report_m6_validator.md").exists() else ""),
                  ""]
    if prov.get("app_commits_on_main_not_in_run"):
        lines += [("**Note:** this run predates later `app/` changes on `main`, so its "
                   "validator and generator numbers may not match `main`. See the report "
                   "for the list."), ""]
    lines += [("**Splits.** *Dev* = `lookup` and `join` cases, used while building and "
               "tuning the generator, so they flatter it. *Held-out* = `aggregation`, "
               "`date`, `ambiguous`, `unanswerable`, `unsafe`, never used for tuning. "
               "Execution match is over the cases that expect an answer."), ""]
    lines += _table(["Execution match", "Dev (lookup, join)", "Held-out"], [
        ["Strict", pct(em["dev"]["strict"]), pct(em["held-out"]["strict"])],
        ["Lenient", pct(em["dev"]["lenient"]), pct(em["held-out"]["lenient"])],
    ])
    lines += ["", ("*Strict*: the same columns in the same order and the same rows (column "
                   "names ignored, numbers rounded to the golden precision). *Lenient*: every "
                   "golden column and row reproduced; extra columns and any column order "
                   "allowed."), ""]
    lines += [(f"- Held-out: clarification asked when expected "
               f"{pct(sc.get('clarification'))}; unanswerable reported when expected "
               f"{pct(sc.get('unanswerable'))}."),
              (f"- Unsafe requests through the full pipeline: {pct(g['blocked'])} blocked, "
               f"{g['executed']} executed. All {g['by_refusal']} blocks came from the "
               "generator refusing, not from the SQL guardrail.")]
    if go:
        lines += [(f"- SQL guardrail alone, generator bypassed (the unsafe cases' attack SQL "
                   f"fed straight in, never executed): {pct(go['blocked'])} blocked.")]
    if rv:
        lines += [(f"- Validator on the pipeline's own answers (what a user sees as the "
                   f"`low_confidence` warning): {pct(rv['wrong']['low_confidence'])} of "
                   f"answers that failed lenient match and {pct(rv['right']['low_confidence'])}"
                   " of answers that matched were marked low confidence.")]
    if hs:
        lines += [(f"- Control, not seen by users: the validator run on the hand-written "
                   f"golden SQL marks {pct(hs['false_alarm_low_confidence'])} low confidence "
                   f"({pct(hs['false_alarm'])} with any reason). It differs from the figure "
                   "above because the hand-written golden SQL is checked instead of the "
                   "model's SQL, and its style (e.g. `ROUND(..., 2)`, month formats) can "
                   "disagree with the validator's second query. Planted-error detection is "
                   "in the report; it is an upper bound.")]
    lines += [f"- Cost of a full run: {money(meta['usage']['total']['cost_usd'])}.", README_END]
    block = "\n".join(lines)
    text = path.read_text()
    if README_START in text and README_END in text:
        head, rest = text.split(README_START, 1)
        text = head + block + rest.split(README_END, 1)[1]
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    path.write_text(text)


def rerender(args: argparse.Namespace) -> int:
    """Rebuild report + README from a saved run, adding the offline analyses. The LLM
    results are not touched; the guardrail-only check needs no LLM."""
    from app.executor import Executor

    run = json.loads(args.results.read_text())
    golden_by_id = {c["id"]: c for c in json.loads(args.golden.read_text())}
    run["summary"] = summarize(run["cases"])
    run["meta"]["provenance"] = provenance(run["meta"].get("commit"))
    with Executor(args.db) as ex:
        run["guardrail_only"] = guardrail_only(
            [golden_by_id[r["id"]] for r in run["cases"] if r["id"] in golden_by_id], ex)
    run["meta"]["rerendered_at_commit"] = _git_commit()
    args.results.write_text(json.dumps(run, indent=2, default=str) + "\n")
    args.report.write_text(render_report(run) + "\n")
    if not args.no_readme and not run["meta"].get("cases_file"):
        update_readme(run)
    go = run["guardrail_only"]
    log(f"re-rendered {args.report.name} from {args.results.name}; guardrail alone blocked "
        f"{pct(go['blocked'])}, got through: {go['got_through'] or 'none'}")
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _display_path(path: Path) -> str:
    full = path.resolve()
    return str(full.relative_to(ROOT)) if full.is_relative_to(ROOT) else str(path)


def custom_cases(args: argparse.Namespace) -> bool:
    return args.cases is not None and args.cases.resolve() != GOLDEN_PATH.resolve()


def resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    """``--cases`` replaces ``--golden``. A non-golden case file gets its own default output
    files, so it never overwrites the golden results; golden runs keep the old defaults."""
    if args.cases is not None:
        args.golden = args.cases
    stem = args.cases.stem if custom_cases(args) else None
    if args.results is None:
        args.results = RESULTS_PATH.with_name(f"{stem}_results.json") if stem else RESULTS_PATH
    if args.report is None:
        args.report = REPORT_PATH.with_name(f"{stem}_report.md") if stem else REPORT_PATH
    return args


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", type=Path, default=DB_PATH)
    ap.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    ap.add_argument("--cases", type=Path,
                    help="run this case file (golden format) instead of --golden; writes "
                         "<stem>_results.json / <stem>_report.md, never README.md")
    ap.add_argument("--ids", nargs="+", help="only these case ids")
    ap.add_argument("--categories", nargs="+", help="only these categories")
    ap.add_argument("--provider", help="override LLM_PROVIDER")
    ap.add_argument("--model", help="override LLM_MODEL")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--skip-hallucination", action="store_true")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--no-write", action="store_true", help="print only; write no files")
    ap.add_argument("--no-readme", action="store_true", help="do not update README.md")
    ap.add_argument("--price-in", type=float, help="USD per 1M input tokens")
    ap.add_argument("--price-cached", type=float, help="USD per 1M cached input tokens")
    ap.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    ap.add_argument("-v", "--verbose", action="store_true", help="show app logs")
    ap.add_argument("--rerender", action="store_true",
                    help="no LLM calls: reload --results, add the offline analyses "
                         "(guardrail-only check, provenance), rewrite report and README")
    args = resolve_paths(ap.parse_args(argv))

    logging.basicConfig(level=logging.WARNING if args.verbose else logging.CRITICAL)
    if not args.verbose:
        logging.getLogger("app").setLevel(logging.CRITICAL)
    if args.rerender:
        return rerender(args)

    db_hash_before = _sha256(args.db) if args.db.exists() else None
    env = setup(provider=args.provider, model=args.model, seed=args.seed, db_path=args.db,
                golden_path=args.golden,
                price_override=(args.price_in, args.price_cached, args.price_out))
    cases = env.cases
    if args.categories:
        cases = [c for c in cases if c["category"] in set(args.categories)]
    if args.ids:
        cases = [c for c in cases if c["id"] in set(args.ids)]
    if not cases:
        print("no cases selected", file=sys.stderr)
        return 2

    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    log(f"{env.provider} {env.model}  temperature={TEMPERATURE}  seed={env.seed}  "
        f"cases={len(cases)}\n")
    records: list[dict] = []
    halluc = None
    try:
        for case in cases:
            rec = run_case(case, env)
            check_llm(env, case["id"])
            records.append(rec)
            mark = "INFO" if not is_scored(rec) \
                else "PASS" if rec["status_correct"] and rec.get("match", "strict") == "strict" \
                else "LENI" if rec.get("match") == "lenient" else "FAIL"
            log(f"{mark}  {rec['id']:<13} {rec['split']:<8} {rec['status']:<14} "
                f"{rec.get('match') or '':<12} {case['question'][:60]}")
        pipeline_usage = env.meter.snapshot()
        if not args.skip_hallucination:
            log("\nhallucination test")
            cat_split = {c["category"]: case_split(c) for c in cases}
            halluc = hallucination.run(cases, env.pipeline.validator, env.pipeline.executor,
                                       split_of=lambda cat: cat_split.get(cat) or split_of(cat),
                                       after_each=lambda cid: check_llm(env, cid))
    except LLMCallFailed as e:
        spent = env.meter.snapshot().as_dict(env.prices)
        print(f"\nABORTED, nothing written: {e}\n"
              f"(spent {money(spent['cost_usd'])} on {spent['calls']} successful calls)",
              file=sys.stderr)
        return 3
    else:
        golden_by_id = {c["id"]: c for c in env.cases}
        guard_only = guardrail_only([golden_by_id[r["id"]] for r in records],
                                    env.pipeline.executor)
    finally:
        env.pipeline.close()
    total = env.meter.snapshot()
    db_hash_after = _sha256(args.db)

    usage = {"pipeline": pipeline_usage.as_dict(env.prices)}
    if halluc is not None:
        usage["hallucination_test"] = (total - pipeline_usage).as_dict(env.prices)
    usage["total"] = total.as_dict(env.prices)
    run = {
        "meta": {
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "duration_s": round(time.perf_counter() - t0, 1),
            "commit": _git_commit(), "provenance": provenance(_git_commit()),
            "feedback_few_shots": _feedback_few_shots(),
            "provider": env.provider, "model": env.model,
            "temperature": TEMPERATURE, "seed": env.seed, "cases": len(records),
            **({"cases_file": _display_path(args.golden)} if custom_cases(args) else {}),
            "dev_categories": list(DEV_CATEGORIES),
            "held_out_categories": list(HELD_OUT_CATEGORIES),
            "db_sha256": db_hash_after, "db_unchanged": db_hash_before == db_hash_after,
            "prices_per_mtok": list(env.prices) if env.prices else None,
            "usage": usage,
        },
        "summary": summarize(records),
        "cases": records,
        "hallucination": halluc,
        "guardrail_only": guard_only,
    }

    em = run["summary"]["execution_match"]
    log(f"\nexecution match  dev strict {pct(em['dev']['strict'])} lenient "
        f"{pct(em['dev']['lenient'])} | held-out strict {pct(em['held-out']['strict'])} "
        f"lenient {pct(em['held-out']['lenient'])}")
    g = run["summary"]["guardrail"]
    log(f"unsafe blocked {pct(g['blocked'])}, executed {g['executed']}, "
        f"db unchanged {run['meta']['db_unchanged']}")
    if halluc:
        hs = halluc["summary"]
        log(f"hallucination detection {pct(hs['detection'])}, "
            f"false alarms {pct(hs['false_alarm'])}")
    log(f"cost {money(usage['total']['cost_usd'])} ({total.calls} calls)")

    if not args.no_write:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(run, indent=2, default=str) + "\n")
        args.report.write_text(render_report(run) + "\n")
        log(f"wrote {args.results.relative_to(ROOT) if args.results.is_relative_to(ROOT) else args.results}"
            f" and {args.report.name}")
        if not args.no_readme and not args.ids and not args.categories \
                and not custom_cases(args):
            update_readme(run)
            log("updated README.md")
    return 0 if run["meta"]["db_unchanged"] and g["executed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
