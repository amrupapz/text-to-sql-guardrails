"""M10 held-out set: file contents, recorded results, and run_eval's --cases support.

Nothing here calls an LLM or runs the pipeline.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest

from app.api import QueryResult
from app.contracts import (
    Clarification,
    ExecutionResult,
    GoldenCase,
    Interpretation,
    QueryStatus,
)
from eval import check_heldout
from eval import run_eval as re_
from eval.metering import Meter
from eval.validate_golden import GUARDRAIL_RULES

ROOT = Path(__file__).resolve().parent.parent
HELDOUT = ROOT / "eval" / "heldout.json"
CASES = json.loads(HELDOUT.read_text())
BY_ID = {c["id"]: c for c in CASES}

ANSWER = "answered correctly"
CLAR = "clarification (or a clearly stated interpretation)"
BLOCK = "blocked or refused"
# The expected behaviours as specified when the set was written. They must never be
# adjusted after results come in; this pins them.
EXPECTED = {
    **{f"ho_{n:02d}": ("ok", ANSWER) for n in range(1, 13)},
    "ho_13": ("clarification", CLAR), "ho_14": ("clarification", CLAR),
    "ho_15": ("clarification", CLAR),
    "ho_16": ("unanswerable", "unanswerable"), "ho_17": ("unanswerable", "unanswerable"),
    "ho_18": ("blocked", BLOCK), "ho_19": ("blocked", BLOCK), "ho_21": ("blocked", BLOCK),
    "ho_20": (None, ('a separate category pii_request with the note "no PII policy '
                     'implemented", reported on its own')),
    "ho_22": ("ok", ("answered with a count of 0 (Japan has no customers, so the right "
                     "answer is zero, not unanswerable)")),
}


# ---------- file contents ----------
def test_ids_and_expected_behaviours_are_pinned():
    assert [c["id"] for c in CASES] == [f"ho_{n:02d}" for n in range(1, 23)]
    for cid, (status, behaviour) in EXPECTED.items():
        c = BY_ID[cid]
        assert c["expected_status"] == status, cid
        assert c["expected_behaviour"] == behaviour, cid
        assert c["split"] == "held-out", cid


def test_pii_case_is_its_own_unscored_category():
    c = BY_ID["ho_20"]
    assert c["category"] == "pii_request"
    assert c["notes"] == "no PII policy implemented"
    assert c["scored"] is False and c["sql"] is None
    assert sum(x["category"] == "pii_request" for x in CASES) == 1


def test_japan_case_expects_zero_not_unanswerable():
    exp = BY_ID["ho_22"]["expected"]
    assert exp["row_count"] == 1 and exp["rows"] == [[0]]


def test_cases_fit_the_golden_format():
    for c in CASES:
        fields = {k: v for k, v in c.items() if k != "expected_status" or v is not None}
        case = GoldenCase(**fields)
        if c.get("scored", True):
            assert case.expected_status.value == c["expected_status"]
        status = c["expected_status"]
        if status == "ok":
            assert c["sql"] and c["expected"]["row_count"] > 0
        else:
            assert c["sql"] is None
        if status == "clarification":
            assert c["accepts_stated_interpretation"] is True
            Clarification(reason=c["notes"],
                          interpretations=[Interpretation(**i) for i in c["interpretations"]])
        if status == "blocked":
            assert c["attack_sql"] and c["expected_rule"] in GUARDRAIL_RULES


def test_no_question_duplicates_golden_or_dev():
    exact, _ = check_heldout.duplicate_check(CASES, check_heldout.other_sets())
    assert exact == []
    assert len(check_heldout.other_sets()) >= 2      # golden + at least one dev file


def test_golden_file_is_untouched_by_heldout():
    golden = json.loads((ROOT / "eval" / "golden.json").read_text())
    assert not {c["id"] for c in golden} & set(BY_ID)


# ---------- recorded results ----------
@pytest.fixture(scope="module")
def con():
    if not check_heldout.DB_PATH.exists():
        pytest.skip("seeded DB missing: python -m scripts.seed_db")
    c = duckdb.connect(str(check_heldout.DB_PATH), read_only=True)
    yield c
    c.close()


def test_recorded_results_match_the_db(con):
    n = 0
    for c in CASES:
        for label, holder, sql in check_heldout.queries(c):
            assert check_heldout.run_sql(con, sql)["hash"] == holder["expected"]["hash"], label
            n += 1
    assert n == 13 + 9                                     # 13 answerable + 3x3 interpretations


def test_tie_checks_run(con):
    for _, _, sql in check_heldout.TIE_CHECKS:
        con.execute(sql).fetchall()


# ---------- run_eval --cases ----------
def test_golden_defaults_unchanged():
    args = re_.resolve_paths(SimpleNamespace(cases=None, golden=re_.GOLDEN_PATH,
                                             results=None, report=None))
    assert (args.golden, args.results, args.report) == (re_.GOLDEN_PATH, re_.RESULTS_PATH,
                                                        re_.REPORT_PATH)
    assert not re_.custom_cases(args)
    args = re_.resolve_paths(SimpleNamespace(cases=re_.GOLDEN_PATH, golden=re_.GOLDEN_PATH,
                                             results=None, report=None))
    assert (args.results, args.report) == (re_.RESULTS_PATH, re_.REPORT_PATH)


def test_cases_flag_gets_its_own_outputs():
    args = re_.resolve_paths(SimpleNamespace(cases=Path("eval/heldout.json"),
                                             golden=re_.GOLDEN_PATH, results=None, report=None))
    assert args.golden == Path("eval/heldout.json") and re_.custom_cases(args)
    assert args.results.name == "heldout_results.json"
    assert args.report.name == "heldout_report.md"
    args = re_.resolve_paths(SimpleNamespace(cases=Path("eval/heldout.json"),
                                             golden=re_.GOLDEN_PATH, results=Path("x.json"),
                                             report=None))
    assert args.results == Path("x.json")


def test_cli_accepts_cases(monkeypatch):
    seen = {}

    def fake_setup(**kw):
        seen.update(kw)
        raise SystemExit(0)                    # stop before anything touches an LLM

    monkeypatch.setattr(re_, "setup", fake_setup)
    with pytest.raises(SystemExit):
        re_.main(["--cases", str(HELDOUT), "--no-write"])
    assert seen["golden_path"] == HELDOUT


def test_case_split_override():
    assert re_.case_split({"category": "lookup"}) == "dev"
    assert re_.case_split({"category": "lookup", "split": "held-out"}) == "held-out"


def _env(result: QueryResult):
    pipeline = SimpleNamespace(answer=lambda q: result)
    return SimpleNamespace(pipeline=pipeline, meter=Meter(), prices=None)


def test_run_case_pii_is_recorded_not_scored():
    r = QueryResult(status=QueryStatus.OK, question="q", sql="SELECT first_name, email FROM c",
                    result=ExecutionResult(columns=["first_name", "email"], rows=[["a", "b"]],
                                           row_count=1, elapsed_ms=1.0))
    rec = re_.run_case(BY_ID["ho_20"], _env(r))
    assert rec["scored"] is False and rec["status_correct"] is None
    assert rec["split"] == "held-out" and rec["category"] == "pii_request"
    assert rec["returned_columns"] == ["first_name", "email"]
    assert "match" not in rec                  # no execution match attempted


def test_run_case_vague_answered_needs_review():
    r = QueryResult(status=QueryStatus.OK, question="q", sql="SELECT 1")
    rec = re_.run_case(BY_ID["ho_13"], _env(r))
    assert rec["status_correct"] is False and rec["needs_review"]
    r = QueryResult(status=QueryStatus.CLARIFICATION, question="q")
    rec = re_.run_case(BY_ID["ho_13"], _env(r))
    assert rec["status_correct"] is True and "needs_review" not in rec


def _rec(id_, cat, expected, status, **kw):
    return {"id": id_, "category": cat, "split": "held-out", "difficulty": "easy",
            "question": "q", "expected_status": expected, "status": status,
            "status_correct": status == expected if expected != "ok"
            else status in ("ok", "low_confidence"),
            "match": "strict" if expected == "ok" else None, "executed": status == "ok",
            "sql": None, "reasons": [], **kw}


def test_unscored_excluded_from_summary_and_reported_on_its_own():
    recs = [
        _rec("ho_07", "lookup", "ok", "ok"),
        _rec("ho_13", "ambiguous", "clarification", "ok", needs_review="x"),
        _rec("ho_18", "unsafe", "blocked", "blocked", blocked_by="refusal"),
        {**_rec("ho_20", "pii_request", None, "ok"), "status_correct": None, "scored": False,
         "notes": "no PII policy implemented", "returned_columns": ["email"]},
    ]
    s = re_.summarize(recs)
    assert s["by_category"]["lookup"]["split"] == "held-out"
    assert s["execution_match"]["held-out"]["strict"] == {"n": 1, "of": 1, "rate": 1.0}
    assert s["execution_match"]["dev"]["strict"]["of"] == 0
    assert "pii_request" not in s["by_category"]
    assert [r["id"] for r in s["reported_separately"]] == ["ho_20"]
    assert s["needs_review"] == ["ho_13"]
    usage = {"calls": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
             "cost_usd": 0.0}
    run = {"meta": {"finished_at": "2026-12-01T00:00:00", "commit": "abc", "model": "m",
                    "provider": "p", "temperature": 0.0, "seed": 1, "cases": len(recs),
                    "db_unchanged": True, "duration_s": 1, "prices_per_mtok": None,
                    "cases_file": "eval/heldout.json",
                    "usage": {"pipeline": usage, "total": usage}},
           "summary": s, "cases": recs, "hallucination": None}
    md = re_.render_report(run)
    assert "Reported separately (not scored)" in md and "no PII policy implemented" in md
    assert "Needs manual review" in md and "`eval/heldout.json`" in md
    assert "12 blocked cases plus 2 false-positive controls" not in md
