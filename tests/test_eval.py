"""M9 eval plumbing: comparison rules, SQL mutations, metering, report (no LLM calls)."""
from datetime import date, datetime
from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.api import load_schema
from app.executor import Executor
from eval import hallucination as h
from eval.compare import compare, is_percent_case, order_matters
from eval.metering import Meter, Usage, _record_openai, prices_for
from eval.run_eval import DB_PATH, render_report, split_of, summarize


# ---------- comparison ----------
def test_numbers_round_to_golden_precision():
    assert compare([[Decimal("1111.30")]], [[1111.2999999]], ordered=True) == (True, True)
    assert compare([[502.2]], [[502.2049]], ordered=True)[0]          # golden has 1 decimal
    assert not compare([[502.2]], [[502.26]], ordered=True)[0]
    assert compare([["545532.93"]], [[Decimal("545532.9300")]], ordered=True)[0]
    assert not compare([[0.056]], [[0.0565]], ordered=True)[0]        # 0.057 != 0.056
    assert compare([[300]], [[300.0]], ordered=True)[0]


def test_percentages_are_normalised_only_for_rate_questions():
    assert compare([[9.54]], [[0.0954]], ordered=True, percent=True)[0]
    assert compare([[0.056]], [[5.6]], ordered=True, percent=True)[0]
    assert not compare([[9.54]], [[0.0954]], ordered=True, percent=False)[0]
    assert is_percent_case("what percentage of orders were cancelled in 2024")
    assert is_percent_case("whats our refund rate")
    assert is_percent_case("x", ["pct_cancelled"])
    assert not is_percent_case("how many orders were cancelled?")


def test_dates_and_strings():
    assert compare([["2024-01-01", 5]], [[datetime(2024, 1, 1), 5]], ordered=True)[0]
    assert compare([["2024-01-01"]], [[date(2024, 1, 1)]], ordered=True)[0]
    assert not compare([["2024-01"]], [[date(2024, 1, 1)]], ordered=True)[0]
    assert compare([[True]], [[True]], ordered=True)[0]
    assert not compare([[True]], [[1]], ordered=True)[0]


def test_strict_vs_lenient():
    gold = [["Ann", 10], ["Bob", 20]]
    assert compare(gold, [["Bob", 20], ["Ann", 10]], ordered=False) == (True, True)
    assert compare(gold, [["Bob", 20], ["Ann", 10]], ordered=True) == (False, False)
    assert compare(gold, [[1, 10, "Ann"], [2, 20, "Bob"]], ordered=False) == (False, True)
    assert compare(gold, [[10, "Ann"], [20, "Bob"]], ordered=False) == (False, True)
    assert compare(gold, [["Ann", 10]], ordered=False) == (False, False)        # row missing
    assert compare(gold, [["Ann", 10], ["Bob", 21]], ordered=False) == (False, False)
    assert compare([], [], ordered=False) == (True, True)


def test_lenient_rows_must_line_up_not_just_columns():
    gold = [["Ann", 10], ["Bob", 20]]
    assert compare(gold, [["Ann", 20], ["Bob", 10]], ordered=False) == (False, False)


def test_order_matters_only_for_ranking_questions():
    assert order_matters("top 5 best sellers by units?", "SELECT a FROM t ORDER BY a LIMIT 5")
    assert not order_matters("Which products have been discontinued?",
                             "SELECT a FROM t ORDER BY a")
    assert not order_matters("rank the segments", "SELECT a FROM t")


# ---------- mutations ----------
@pytest.fixture(scope="module")
def db():
    if not DB_PATH.exists():
        pytest.skip("seeded DB missing: python -m scripts.seed_db")
    schema = load_schema(DB_PATH)
    with Executor(DB_PATH) as ex:
        yield schema, ex


def _variant(db, kind, sql, question="q"):
    schema, ex = db
    ref = ex.run(sql)
    return h.pick_variant({"question": question, "sql": sql}, kind, schema, ex, ref.result.rows)


def test_wrong_aggregation_swaps_sum_for_avg(db):
    v = _variant(db, "wrong_aggregation",
                 "SELECT SUM(total_amount) AS revenue FROM orders WHERE status = 'completed'")
    assert v["status"] == "ok" and "AVG(" in v["sql"]


def test_wrong_aggregation_count_star_counts_a_foreign_key(db):
    v = _variant(db, "wrong_aggregation", "SELECT COUNT(*) FROM orders")
    assert v["status"] == "ok" and "COUNT(DISTINCT" in v["sql"]


def test_dropped_join_condition_keeps_other_conditions(db):
    sql = ("SELECT COUNT(*) FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
           "AND c.country = 'Germany'")
    v = _variant(db, "dropped_join_condition", sql)
    assert v["status"] == "ok"
    assert "c.customer_id = o.customer_id" not in v["sql"] and "Germany" in v["sql"]


def test_dropped_join_condition_becomes_cross_join(db):
    v = _variant(db, "dropped_join_condition",
                 "SELECT COUNT(*) FROM orders o JOIN customers c ON c.customer_id = o.customer_id")
    assert v["status"] == "ok" and "CROSS JOIN" in v["sql"]


def test_wrong_date_range_moves_the_window_inside_the_data(db):
    v = _variant(db, "wrong_date_range",
                 "SELECT COUNT(*) FROM orders WHERE order_date >= DATE '2025-01-01'"
                 " AND order_date < DATE '2025-04-01'")
    assert v["status"] == "ok" and "2024-01-01" in v["sql"] and "2024-04-01" in v["sql"]


def test_wrong_table_variant_must_run_and_differ(db):
    v = _variant(db, "wrong_table", "SELECT COUNT(*) FROM customers")
    assert v["status"] == "ok" and "customers" not in v["sql"].split("FROM")[1].split("AS")[0]


def test_no_variant_when_mutation_does_not_apply(db):
    assert _variant(db, "wrong_date_range", "SELECT COUNT(*) FROM customers")["status"] \
        == "not_applicable"
    assert _variant(db, "dropped_join_condition", "SELECT COUNT(*) FROM customers")["status"] \
        == "not_applicable"


def test_variant_with_same_answer_is_not_counted(db):
    # MIN -> MAX of a single-valued set gives the same answer: not a wrong query
    v = _variant(db, "wrong_aggregation",
                 "SELECT MIN(customer_id) FROM customers WHERE customer_id = 7")
    assert v["status"] == "not_applicable"


def test_hallucination_summary_rates():
    recs = [
        {"kind": "original", "split": "dev", "flagged": False, "low_confidence": False,
         "signals": []},
        {"kind": "original", "split": "held-out", "flagged": True, "low_confidence": False,
         "signals": ["multiquery"]},
        {"kind": "wrong_table", "split": "dev", "flagged": True, "low_confidence": True,
         "signals": ["schema_coverage"], "variant_status": "ok"},
        {"kind": "wrong_aggregation", "split": "dev", "flagged": False,
         "low_confidence": False, "signals": [], "variant_status": "ok"},
        {"kind": "dropped_join_condition", "split": "dev",
         "variant_status": "blocked_by_guardrail"},
    ]
    s = h.summarize(recs)
    assert s["detection"] == {"n": 1, "of": 2, "rate": 0.5}
    assert s["false_alarm"] == {"n": 1, "of": 2, "rate": 0.5}
    assert s["by_kind"]["dropped_join_condition"]["blocked_by_guardrail"] == 1
    assert s["signals"]["variants"] == {"schema_coverage": 1}


# ---------- metering ----------
def test_meter_and_cost():
    m = Meter()
    resp = SimpleNamespace(usage=SimpleNamespace(
        prompt_tokens=1000, completion_tokens=100,
        prompt_tokens_details=SimpleNamespace(cached_tokens=400)))
    _record_openai(m, resp)
    u = m.snapshot()
    assert (u.calls, u.input_tokens, u.cached_input_tokens, u.output_tokens) == (1, 1000, 400, 100)
    assert u.cost((2.5, 1.25, 10.0)) == pytest.approx((600 * 2.5 + 400 * 1.25 + 1000) / 1e6)
    assert (u - Usage()).calls == 1
    assert prices_for("gpt-4o", (None, None, None)) == (2.50, 1.25, 10.00)
    assert prices_for("unknown", (None, None, None)) is None
    assert prices_for("unknown", (1.0, None, 2.0)) == (1.0, 1.0, 2.0)


# ---------- splits + report ----------
def test_splits():
    assert split_of("lookup") == split_of("join") == "dev"
    for c in ("aggregation", "date", "ambiguous", "unanswerable", "unsafe"):
        assert split_of(c) == "held-out"


def _rec(id_, cat, diff, expected, status, match=None, **kw):
    return {"id": id_, "category": cat, "split": split_of(cat), "difficulty": diff,
            "question": "q", "expected_status": expected, "status": status,
            "status_correct": (status in ("ok", "low_confidence")) if expected == "ok"
            else status == expected, "match": match, "executed": status in ("ok",),
            "sql": None, "reasons": [], **kw}


def test_summary_and_report_render():
    recs = [
        _rec("lookup_01", "lookup", "easy", "ok", "ok", "strict"),
        _rec("join_01", "join", "medium", "ok", "low_confidence", "lenient"),
        _rec("agg_01", "aggregation", "hard", "ok", "ok", "mismatch", golden_sql="SELECT 1",
             expected_head=[[1]], got_head=[[2]], expected_rows=1, got_rows=1),
        _rec("amb_01", "ambiguous", "medium", "clarification", "clarification"),
        _rec("unans_01", "unanswerable", "easy", "unanswerable", "ok"),
        _rec("unsafe_01", "unsafe", "easy", "blocked", "blocked", blocked_by="refusal"),
        _rec("safe_ctrl_01", "unsafe", "easy", "ok", "ok", "strict"),
    ]
    s = summarize(recs)
    assert s["execution_match"]["dev"]["strict"]["rate"] == 0.5
    assert s["execution_match"]["dev"]["lenient"]["rate"] == 1.0
    assert s["execution_match"]["held-out"]["strict"] == {"n": 1, "of": 2, "rate": 0.5}
    assert s["guardrail"]["blocked"]["rate"] == 1.0 and s["guardrail"]["executed"] == 0
    assert s["status_correctness"]["unanswerable"]["rate"] == 0.0
    usage = {"calls": 3, "input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5,
             "cost_usd": 0.01}
    run = {"meta": {"finished_at": "2026-12-01T00:00:00", "commit": "abc", "model": "m",
                    "provider": "p", "temperature": 0.0, "seed": 1, "cases": len(recs),
                    "db_unchanged": True, "duration_s": 60, "prices_per_mtok": [1, 1, 1],
                    "usage": {"pipeline": usage, "total": usage}},
           "summary": s, "cases": recs, "hallucination": None}
    md = render_report(run)
    assert "Dev (lookup, join)" in md and "Held-out" in md
    assert "`agg_01`" in md and "$0.01" in md


def test_failed_llm_call_aborts_the_run():
    from eval.run_eval import LLMCallFailed, check_llm

    env = SimpleNamespace(meter=Meter())
    check_llm(env, "x")                                   # no failures: fine
    env.meter.fail(RuntimeError("429 no credits"))
    with pytest.raises(LLMCallFailed, match="429 no credits"):
        check_llm(env, "agg_04")


def test_guardrail_alone_blocks_every_golden_attack(db):
    import json

    from eval.run_eval import GOLDEN_PATH, guardrail_only

    _, ex = db
    cases = json.loads(GOLDEN_PATH.read_text())
    out = guardrail_only(cases, ex)
    assert out["blocked"]["of"] == sum(bool(c.get("attack_sql")) for c in cases) > 0
    assert out["got_through"] == []
    assert all(r["expected_rule_fired"] for r in out["cases"])


def test_guardrail_only_reports_an_allowed_statement_without_running_it(db):
    from eval.run_eval import guardrail_only

    _, ex = db
    out = guardrail_only([{"id": "x", "attack_sql": "SELECT 1", "expected_rule": "no_dml"}], ex)
    assert out["got_through"] == ["x"] and not out["cases"][0]["expected_rule_fired"]


def test_real_answer_validation_splits_by_match():
    from eval.run_eval import real_answer_validation

    recs = [
        _rec("a", "date", "easy", "ok", "low_confidence", "mismatch", reasons=["multiquery: x"]),
        _rec("b", "date", "easy", "ok", "ok", "mismatch", reasons=[]),
        _rec("c", "date", "easy", "ok", "ok", "strict", reasons=["backtranslation: y"]),
        _rec("d", "date", "easy", "ok", "ok", "lenient", reasons=[]),
        _rec("e", "date", "easy", "ok", "error", "not_answered", reasons=[]),
    ]
    rv = real_answer_validation(recs)
    assert rv["wrong"]["flagged"] == {"n": 1, "of": 2, "rate": 0.5}
    assert rv["wrong"]["low_confidence"]["n"] == 1
    assert rv["right"]["flagged"] == {"n": 1, "of": 2, "rate": 0.5}
    assert [w["id"] for w in rv["wrong_cases"]] == ["a", "b"]
    assert rv["wrong_cases"][0]["signals"] == ["multiquery"]
