"""M6: hallucination detection. FakeLLM only; a freshly seeded DuckDB file for execution."""
from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal

import pytest

from app.contracts import ExecutionResult, GeneratedSQL, ValidationReport
from app.executor import Executor
from app.llm import FakeLLM
from app.schema import introspect
from app.validator import (
    JUDGE_RULES,
    AltSQL,
    DataProfile,
    SameQuestion,
    Thresholds,
    Validator,
    aggregation_intents,
    backtranslation_score,
    compare_results,
    question_periods,
    sql_date_intervals,
    suspicion_reasons,
)
from eval.validate_golden import GOLDEN_PATH
from scripts.seed_db import seed
from tests.planted_translations import BAD, GOOD, KINDS, PLANTED, evaluate


# ---------- fixtures ----------
@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("m6") / "shop.duckdb"
    seed(path)
    return path


@pytest.fixture(scope="module")
def schema(db_path):
    return introspect(f"duckdb:///{db_path}")


@pytest.fixture(scope="module")
def ex(db_path, schema):  # introspect (and close) before the read-only connection opens
    with Executor(db_path, timeout_s=10.0) as e:
        yield e


@pytest.fixture(scope="module")
def profile(ex, schema):
    return DataProfile.from_executor(ex, schema)


def _llm(bt: str | None = None, alt: str | None = None) -> FakeLLM:
    fake = FakeLLM()
    if bt is not None:
        fake.queue_text(bt)
    if alt is not None:
        fake.queue_model(AltSQL(sql=alt))
    return fake


def _v(schema, ex, profile, bt=None, alt=None, **kw) -> Validator:
    return Validator(_llm(bt, alt), schema, ex, profile=profile, **kw)


def _checks(flags) -> set[str]:
    return {f.check for f in flags}


def _result(columns, rows, truncated=False) -> ExecutionResult:
    return ExecutionResult(columns=columns, rows=rows, row_count=len(rows),
                           truncated=truncated, elapsed_ms=1.0)


# ---------- data profile ----------
def test_profile_reads_row_counts_and_spans(profile):
    assert profile.row_counts["orders"] == 1500
    assert profile.row_counts["customers"] == 300
    assert profile.date_span("order_date") == (date(2024, 1, 1), date(2025, 6, 30))
    lo, hi, total = profile.numeric["orders.total_amount"]
    assert 0 < lo < hi < total


# ---------- syntax ----------
@pytest.mark.parametrize("sql", ["SELEC * FROM orders", "", "DELETE FROM orders",
                                 "SELECT 1; DROP TABLE orders"])
def test_invalid_or_write_sql_is_not_syntax_valid(schema, ex, profile, sql):
    report = _v(schema, ex, profile, bt="whatever").validate("How many orders?", sql)
    assert isinstance(report, ValidationReport)
    assert report.syntax_valid is False
    assert "syntax" in " ".join(suspicion_reasons(report))


def test_execution_error_marks_syntax_invalid(schema, ex, profile):
    report = _v(schema, ex, profile, bt="x", alt="SELECT 1").validate(
        "How many orders?", "SELECT COUNT(*) FROM orders WHERE nope = 1")
    assert report.syntax_valid is False


# ---------- back-translation ----------
def test_backtranslation_prompt_contains_sql_not_question(schema, ex, profile):
    fake = _llm("How many orders are there?", "SELECT COUNT(order_id) FROM orders")
    Validator(fake, schema, ex, profile=profile).validate(
        "Tell me the orders count please", "SELECT COUNT(*) FROM orders")
    text_calls = [c for c in fake.calls if c["kind"] == "text"]
    assert len(text_calls) == 1
    assert "SELECT COUNT(*) FROM orders" in text_calls[0]["user"]
    assert "orders count please" not in text_calls[0]["user"] + text_calls[0]["system"]


def test_backtranslation_score_is_bounded_and_identity_is_one():
    q = "How many orders were placed in March 2025?"
    assert backtranslation_score(q, q) == pytest.approx(1.0)
    assert 0.0 <= backtranslation_score(q, "Weather in Paris") <= 1.0


def test_backtranslation_score_ranks_paraphrase_above_wrong_meaning():
    q = "What is the average order total for web orders in 2024?"
    para = "What is the mean total amount of orders placed via the web channel in 2024?"
    wrong_agg = "What is the sum of total amounts of web channel orders in 2024?"
    wrong_date = "What is the average total amount of web channel orders in 2023?"
    wrong_entity = "What is the average price of products?"
    good = backtranslation_score(q, para)
    for bad in (wrong_agg, wrong_date, wrong_entity):
        assert backtranslation_score(q, bad) < good
        assert backtranslation_score(q, bad) < Thresholds().backtranslation <= good


def test_backtranslation_uses_injected_embedder():
    class Const:
        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]
    q, bt = "How many customers?", "Count of customers"
    assert backtranslation_score(q, bt, embedder=Const()) == pytest.approx(1.0)


def test_backtranslation_llm_failure_leaves_fields_empty(schema, ex, profile):
    report = _v(schema, ex, profile, alt="SELECT COUNT(*) FROM orders").validate(
        "How many orders?", "SELECT COUNT(*) FROM orders")   # no text queued -> LLM raises
    assert report.backtranslated_question is None
    assert report.backtranslation_score is None
    assert report.syntax_valid is True


def test_report_records_backtranslation(schema, ex, profile):
    report = _v(schema, ex, profile, bt="How many orders are there in total?",
                alt="SELECT COUNT(order_id) FROM orders").validate(
        "How many orders do we have?", "SELECT COUNT(*) FROM orders")
    assert report.backtranslated_question == "How many orders are there in total?"
    assert report.backtranslation_score > Thresholds().backtranslation


# ---------- question parsing helpers ----------
@pytest.mark.parametrize("text,expected", [
    ("orders in 2024", [(date(2024, 1, 1), date(2025, 1, 1))]),
    ("revenue in March 2025", [(date(2025, 3, 1), date(2025, 4, 1))]),
    ("orders in Q4 '24", [(date(2024, 10, 1), date(2025, 1, 1))]),
    ("the second quarter of 2024", [(date(2024, 4, 1), date(2024, 7, 1))]),
    ("first half of 2025", [(date(2025, 1, 1), date(2025, 7, 1))]),
    ("H2 2024", [(date(2024, 7, 1), date(2025, 1, 1))]),
    ("orders on 2025-06-15", [(date(2025, 6, 15), date(2025, 6, 16))]),
    ("how many customers", []),
])
def test_question_periods(text, expected):
    assert question_periods(text) == expected


@pytest.mark.parametrize("text,intents", [
    ("What is the average order value?", {"avg"}),
    ("How many orders were placed?", {"count"}),
    ("What is the highest price?", {"max"}),
    ("cheapest product", {"min"}),
    ("What was our revenue?", {"sum"}),
    ("List the customers in Berlin", set()),
])
def test_aggregation_intents(text, intents):
    assert aggregation_intents(text) == intents


@pytest.mark.parametrize("sql,expected", [
    ("SELECT 1 FROM orders WHERE order_date >= DATE '2024-04-01' AND order_date < '2024-07-01'",
     {"order_date": (date(2024, 4, 1), date(2024, 7, 1))}),
    ("SELECT 1 FROM orders WHERE order_date BETWEEN '2024-01-01' AND '2024-12-31'",
     {"order_date": (date(2024, 1, 1), date(2025, 1, 1))}),
    ("SELECT 1 FROM orders WHERE year(order_date) = 2024 AND month(order_date) = 3",
     {"order_date": (date(2024, 3, 1), date(2024, 4, 1))}),
    (("SELECT 1 FROM orders WHERE EXTRACT(YEAR FROM order_date) = 2025 "
     "AND quarter(order_date) = 2"), {"order_date": (date(2025, 4, 1), date(2025, 7, 1))}),
    ("SELECT 1 FROM orders WHERE date_trunc('month', order_date) = DATE '2025-01-01'",
     {"order_date": (date(2025, 1, 1), date(2025, 2, 1))}),
    ("SELECT 1 FROM customers WHERE signup_date > '2024-12-31'",
     {"signup_date": (date(2025, 1, 1), None)}),
    ("SELECT 1 FROM orders WHERE order_date < '2024-01-01' OR order_date > '2025-01-01'", {}),
])
def test_sql_date_intervals(schema, sql, expected):
    assert sql_date_intervals(sql, schema) == expected


# ---------- sanity checks ----------
def test_clean_query_has_no_sanity_flags(schema, ex, profile):
    sql = ("SELECT c.country, COUNT(*) AS n FROM orders o JOIN customers c "
           "ON c.customer_id = o.customer_id WHERE o.order_date >= DATE '2025-01-01' "
           "AND o.order_date < DATE '2025-04-01' GROUP BY c.country")
    v = _v(schema, ex, profile)
    flags = v.sanity_checks("How many orders came from each country in Q1 2025?", sql,
                            ex.run(sql).result)
    assert flags == []


def test_flags_date_filter_outside_data_span(schema, ex, profile):
    sql = "SELECT COUNT(*) FROM orders WHERE order_date >= '2022-01-01' AND order_date < '2023-01-01'"
    flags = _v(schema, ex, profile).sanity_checks("How many orders in 2022?", sql,
                                                  ex.run(sql).result)
    assert "date_out_of_range" in _checks(flags)
    assert "empty_result" in _checks(flags)


def test_flags_date_range_that_differs_from_question(schema, ex, profile):
    sql = ("SELECT COUNT(*) FROM orders WHERE order_date >= '2024-01-01' "
           "AND order_date < '2024-04-01'")
    flags = _v(schema, ex, profile).sanity_checks(
        "How many orders in the third quarter of 2024?", sql, ex.run(sql).result)
    assert "date_range_mismatch" in _checks(flags)


def test_open_ended_filter_matching_question_after_clipping_is_fine(schema, ex, profile):
    # data ends 2025-06-30, so ">= 2025-01-01" is the same as "in 2025"
    sql = "SELECT COUNT(*) FROM orders WHERE order_date >= '2025-01-01'"
    flags = _v(schema, ex, profile).sanity_checks("How many orders in 2025?", sql,
                                                  ex.run(sql).result)
    assert flags == []


def test_flags_missing_date_filter(schema, ex, profile):
    sql = "SELECT COUNT(*) FROM orders WHERE channel = 'web'"
    flags = _v(schema, ex, profile).sanity_checks("How many web orders in 2024?", sql,
                                                  ex.run(sql).result)
    assert "date_filter_missing" in _checks(flags)


def test_skips_date_mismatch_for_explicit_ranges(schema, ex, profile):
    sql = ("SELECT COUNT(*) FROM orders WHERE order_date BETWEEN '2025-02-01' "
           "AND '2025-03-31'")
    flags = _v(schema, ex, profile).sanity_checks(
        "orders between feb 1 and march 31 2025", sql, ex.run(sql).result)
    assert "date_range_mismatch" not in _checks(flags)


@pytest.mark.parametrize("sql", [
    "SELECT c.first_name, o.order_id FROM orders o, customers c WHERE o.order_id < 3",
    "SELECT c.first_name, o.order_id FROM orders o CROSS JOIN customers c WHERE o.order_id < 3",
    "SELECT c.first_name, o.order_id FROM orders o JOIN customers c ON TRUE WHERE o.order_id < 3",
    ("SELECT c.first_name, o.order_id FROM orders o JOIN customers c ON o.total_amount > 10 "
    "WHERE o.order_id < 3"),
])
def test_flags_missing_join_condition(schema, ex, profile, sql):
    flags = _v(schema, ex, profile).sanity_checks("Which customers placed orders 1 and 2?",
                                                  sql, ex.run(sql).result)
    assert "missing_join_condition" in _checks(flags)


@pytest.mark.parametrize("sql", [
    "SELECT c.first_name FROM orders o JOIN customers c ON c.customer_id = o.customer_id",
    "SELECT c.first_name FROM orders o JOIN customers c USING (customer_id)",
    "SELECT c.first_name FROM orders o, customers c WHERE o.customer_id = c.customer_id",
    ("SELECT o.order_id FROM orders o CROSS JOIN (SELECT AVG(total_amount) AS a FROM orders) s "
    "WHERE o.total_amount > s.a"),
    ("SELECT c.name FROM categories c WHERE EXISTS (SELECT 1 FROM products p "
    "WHERE p.category_id = c.category_id)"),
])
def test_linked_joins_are_not_flagged(schema, sql):
    v = Validator(FakeLLM(), schema)
    assert not {"missing_join_condition", "join_not_on_foreign_key"} & _checks(
        v.sanity_checks("list customer names", sql, None))


def test_flags_join_on_non_foreign_key_columns(schema):
    sql = "SELECT SUM(o.total_amount) FROM orders o JOIN customers c ON c.customer_id = o.order_id"
    flags = Validator(FakeLLM(), schema).sanity_checks("revenue by customer", sql, None)
    assert "join_not_on_foreign_key" in _checks(flags)


def test_flags_row_explosion_from_cross_join(schema, ex, profile):
    sql = "SELECT c.first_name, p.name FROM customers c CROSS JOIN products p"
    flags = _v(schema, ex, profile).sanity_checks("customer names and products", sql,
                                                  ex.run(sql).result)
    assert "row_explosion" in _checks(flags)


def test_flags_count_larger_than_any_table(schema, ex, profile):
    sql = "SELECT COUNT(*) FROM orders o JOIN customers c ON c.country = 'USA'"
    flags = _v(schema, ex, profile).sanity_checks("How many orders from the USA?", sql,
                                                  ex.run(sql).result)
    assert "row_explosion" in _checks(flags)


def test_flags_sum_larger_than_column_total(schema, ex, profile):
    sql = ("SELECT SUM(o.total_amount) FROM orders o JOIN order_items oi ON oi.order_id = o.order_id "
           "JOIN products p ON TRUE")
    flags = _v(schema, ex, profile).sanity_checks("What is our total revenue?", sql,
                                                  ex.run(sql).result)
    assert "aggregate_out_of_range" in _checks(flags)


def test_flags_average_outside_column_range(schema, profile):
    v = Validator(FakeLLM(), schema, profile=profile)
    flags = v.sanity_checks("average order total", "SELECT AVG(total_amount) FROM orders",
                            _result(["avg"], [[Decimal(999999)]]))
    assert "aggregate_out_of_range" in _checks(flags)


def test_flags_null_heavy_column(schema, ex, profile):
    sql = ("SELECT c.customer_id, o.order_id FROM customers c LEFT JOIN orders o "
           "ON o.customer_id = c.customer_id AND o.channel = 'fax'")
    flags = _v(schema, ex, profile).sanity_checks("customers and their orders", sql,
                                                  ex.run(sql).result)
    assert "null_heavy_column" in _checks(flags)


def test_flags_result_dates_outside_data_span(schema, profile):
    v = Validator(FakeLLM(), schema, profile=profile)
    flags = v.sanity_checks("When was the last order?", "SELECT MAX(order_date) FROM orders",
                            _result(["max"], [[date(2031, 1, 1)]]))
    assert "date_out_of_range" in _checks(flags)


@pytest.mark.parametrize("question,sql", [
    ("What is the average order total?", "SELECT SUM(total_amount) FROM orders"),
    ("What is the highest product price?", "SELECT AVG(price) FROM products"),
    ("What is the smallest order total?", "SELECT MAX(total_amount) FROM orders"),
    ("How many customers do we have in Canada?",
     "SELECT first_name FROM customers WHERE country = 'Canada'"),
])
def test_flags_aggregation_mismatch(schema, question, sql):
    flags = Validator(FakeLLM(), schema).sanity_checks(question, sql, None)
    assert "aggregation_mismatch" in _checks(flags)


@pytest.mark.parametrize("question,sql", [
    ("What is the average order total?", "SELECT SUM(total_amount) / COUNT(*) FROM orders"),
    ("What is the highest product price?", "SELECT price FROM products ORDER BY price DESC LIMIT 1"),
    ("How many units were sold?", "SELECT SUM(quantity) FROM order_items"),
])
def test_equivalent_aggregations_are_not_flagged(schema, question, sql):
    flags = Validator(FakeLLM(), schema).sanity_checks(question, sql, None)
    assert "aggregation_mismatch" not in _checks(flags)


def test_flags_unknown_tables_and_columns(schema):
    flags = Validator(FakeLLM(), schema).sanity_checks(
        "reviews", "SELECT r.stars, o.ghost FROM reviews r JOIN orders o ON o.order_id = r.order_id",
        None)
    assert {"unknown_table", "unknown_column"} <= _checks(flags)


# ---------- multi-query ----------
def test_compare_results_ignores_column_order_names_and_numeric_types():
    a = _result(["country", "n"], [["UK", 3], ["USA", 10]])
    b = _result(["cnt", "c"], [[10.0, "USA"], [Decimal(3), "UK"]])
    agree, _ = compare_results(a, b)
    assert agree


def test_compare_results_allows_extra_columns_in_one_side():
    a = _result(["name"], [["x"], ["y"]])
    b = _result(["id", "name"], [[1, "x"], [2, "y"]])
    assert compare_results(a, b)[0]


def test_compare_results_reports_divergence():
    agree, detail = compare_results(_result(["n"], [[3]]), _result(["n"], [[4]]))
    assert not agree and "3" in detail and "4" in detail
    agree, detail = compare_results(_result(["n"], [[4]]), _result(["n"], [[3], [4]]))
    assert not agree and "row" in detail


def test_compare_results_prefix_is_minor_agreement():
    """A LIMIT 1 query whose row is the first row of the other result agrees."""
    primary = _result(["customer_id", "name", "spent"],
                      [[i, f"c{i}", 1000.0 - i] for i in range(10)])
    alt = _result(["total", "id"], [[Decimal(1000), 0]])
    for a, b in ((primary, alt), (alt, primary)):
        agree, detail = compare_results(a, b)
        assert agree and detail.startswith("minor:")


def test_compare_results_prefix_needs_same_order_and_values():
    long_ = _result(["id", "v"], [[1, 10], [2, 20], [3, 30]])
    assert not compare_results(long_, _result(["id", "v"], [[2, 20]]))[0]     # not first
    assert not compare_results(long_, _result(["id", "v"], [[2, 20], [1, 10]]))[0]
    assert not compare_results(long_, _result(["id", "v"], [[1, 11]]))[0]     # value differs
    assert not compare_results(long_, _result(["id"], []))[0]                  # empty side
    assert compare_results(long_, _result(["v", "id"], [[10, 1], [20, 2]]))[0]


def test_alt_rules_forbid_unrequested_limit():
    from app.validator import ALT_RULES
    assert "LIMIT" in ALT_RULES and "does not ask for" in ALT_RULES


def test_multiquery_agreement(schema, ex, profile):
    v = _v(schema, ex, profile, bt="How many web orders are there?",
           alt="SELECT COUNT(order_id) FROM orders WHERE order_id IN "
               "(SELECT order_id FROM orders WHERE channel = 'web')")
    out = v.validate_detailed("How many web orders?",
                              "SELECT COUNT(*) FROM orders WHERE channel = 'web'")
    assert out.report.multiquery_agree is True
    assert out.report.alt_sql.startswith("SELECT COUNT(order_id)")
    assert out.alt_result is not None and out.divergence is None


def test_multiquery_divergence_shows_both(schema, ex, profile):
    v = _v(schema, ex, profile, bt="x", alt="SELECT COUNT(*) FROM orders")
    out = v.validate_detailed("How many web orders?",
                              "SELECT COUNT(*) FROM orders WHERE channel = 'web'")
    assert out.report.multiquery_agree is False
    assert out.primary_result.rows != out.alt_result.rows
    assert out.divergence
    assert any(r.startswith("multiquery") for r in suspicion_reasons(out.report))


def test_alt_prompt_is_independent_of_primary_sql(schema, ex, profile):
    fake = _llm("x", "SELECT COUNT(*) FROM orders")
    primary = "SELECT COUNT(*) FROM orders WHERE channel = 'web'"
    Validator(fake, schema, ex, profile=profile).validate("How many web orders?", primary)
    alt_call = next(c for c in fake.calls if c["kind"] == "structured")
    assert alt_call["model"] == "AltSQL"
    assert "How many web orders?" in alt_call["user"]
    assert primary not in alt_call["system"] + alt_call["user"]
    assert "CREATE TABLE orders" in alt_call["system"]


# ---------- back-translation judge ----------
_DATE_Q = "How many orders were placed in the second quarter of 2024?"
_DATE_SQL = ("SELECT COUNT(*) FROM orders WHERE order_date >= DATE '2024-04-01' "
             "AND order_date < DATE '2024-07-01'")
_DATE_BT = "What is the count of rows in orders with order_date from 2024-04-01 to 2024-06-30?"


def test_judge_same_scores_one_where_lexical_score_is_low(schema, ex, profile):
    assert backtranslation_score(_DATE_Q, _DATE_BT) < 0.5     # the old lexical false alarm
    fake = _llm(_DATE_BT, "SELECT COUNT(order_id) FROM orders WHERE year(order_date) = 2024 "
                          "AND quarter(order_date) = 2")
    fake.queue_model(SameQuestion(reason="Q2 2024 is April to June 2024.", verdict="same"))
    out = Validator(fake, schema, ex, profile=profile).validate_detailed(_DATE_Q, _DATE_SQL)
    assert out.report.backtranslation_score == 1.0
    assert out.judge_reason == "Q2 2024 is April to June 2024."
    assert suspicion_reasons(out.report) == []
    judge_call = fake.calls[-1]
    assert judge_call["model"] == "SameQuestion"
    assert _DATE_Q in judge_call["user"] and _DATE_BT in judge_call["user"]
    assert judge_call["system"].startswith(JUDGE_RULES)


@pytest.mark.parametrize(("verdict", "score", "flagged"),
                         [("different", 0.0, True), ("minor_difference", 0.75, False)])
def test_judge_verdict_scores(schema, ex, profile, verdict, score, flagged):
    fake = _llm("How many orders were placed in the first quarter of 2024?",
                "SELECT COUNT(order_id) FROM orders WHERE year(order_date) = 2024 "
                "AND quarter(order_date) = 2")
    fake.queue_model(SameQuestion(reason="r", verdict=verdict))
    report = Validator(fake, schema, ex, profile=profile).validate(_DATE_Q, _DATE_SQL)
    assert report.backtranslation_score == score
    assert any(r.startswith("backtranslation") for r in suspicion_reasons(report)) is flagged


def test_judge_failure_falls_back_to_heuristic(schema, ex, profile):
    bt = "How many orders were placed in the second quarter of 2024?"
    v = _v(schema, ex, profile, bt=bt, alt="SELECT COUNT(*) FROM orders")  # no judge queued
    out = v.validate_detailed(_DATE_Q, _DATE_SQL)
    assert out.report.backtranslation_score == pytest.approx(backtranslation_score(_DATE_Q, bt))
    assert out.judge_reason is None


def test_multiquery_limit_prefix_agrees(schema, ex, profile):
    q = "Who are our best customers by total spend?"
    primary = ("SELECT c.customer_id, SUM(o.total_amount) AS spent FROM customers c "
               "JOIN orders o ON o.customer_id = c.customer_id GROUP BY c.customer_id "
               "ORDER BY spent DESC, c.customer_id LIMIT 10")
    alt = ("SELECT customer_id, SUM(total_amount) AS s FROM orders GROUP BY customer_id "
           "ORDER BY s DESC, customer_id LIMIT 1")
    out = _v(schema, ex, profile, bt="x", alt=alt).validate_detailed(q, primary)
    assert out.report.multiquery_agree is True
    assert out.divergence.startswith("minor:")


def test_multiquery_prefix_without_limit_is_coincidence(schema, ex, profile):
    """A 1-row result that merely happens to equal the other's first row, with no LIMIT
    cutting it off, is a real disagreement (seen with a real model: 'which puzzles')."""
    primary = "SELECT product_id FROM products WHERE product_id = 1"
    alt = "SELECT product_id FROM products WHERE product_id <= 5 ORDER BY product_id"
    out = _v(schema, ex, profile, bt="x", alt=alt).validate_detailed("which items", primary)
    assert out.report.multiquery_agree is False


_BEST_Q = "Who are our best customers? (Highest revenue)"
_BEST_PRIMARY = (
    "SELECT c.customer_id, c.first_name, c.last_name, SUM(o.total_amount) AS revenue "
    "FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
    "WHERE o.status = 'completed' GROUP BY c.customer_id, c.first_name, c.last_name "
    "ORDER BY revenue DESC LIMIT 10")


@pytest.mark.parametrize("alt", [
    # the real-model case: the top customer picked with a MAX() subquery, no LIMIT
    ("WITH cr AS (SELECT o.customer_id, SUM(o.total_amount) AS revenue FROM orders o "
     "WHERE o.status = 'completed' GROUP BY o.customer_id) "
     "SELECT c.first_name, c.last_name, cr.revenue FROM cr "
     "JOIN customers c ON c.customer_id = cr.customer_id "
     "WHERE cr.revenue = (SELECT MAX(revenue) FROM cr)"),
    # ... or with ROW_NUMBER()
    ("SELECT customer_id, revenue FROM (SELECT customer_id, SUM(total_amount) AS revenue, "
     "ROW_NUMBER() OVER (ORDER BY SUM(total_amount) DESC) AS rn FROM orders "
     "WHERE status = 'completed' GROUP BY customer_id) WHERE rn <= 3"),
], ids=["max_subquery", "row_number"])
def test_multiquery_top_rows_of_ordered_primary_agree(schema, ex, profile, alt):
    out = _v(schema, ex, profile, bt="x", alt=alt).validate_detailed(_BEST_Q, _BEST_PRIMARY)
    assert out.primary_result.row_count == 10
    assert out.alt_result.row_count < 10
    assert out.report.multiquery_agree is True
    assert out.divergence.startswith("minor:")
    assert not any(r.startswith("multiquery") for r in suspicion_reasons(out.report))


def test_multiquery_unordered_primary_first_row_match_still_disagrees(schema, ex, profile):
    """Same shape as above, but the primary has no ORDER BY: its first row means nothing,
    so a second query returning just that row is not agreement."""
    primary = "SELECT product_id FROM products WHERE product_id <= 5"
    alt = "SELECT product_id FROM products WHERE product_id = (SELECT MIN(product_id) " \
          "FROM products)"
    out = _v(schema, ex, profile, bt="x", alt=alt).validate_detailed("which items", primary)
    assert out.alt_result.rows[0][0] == out.primary_result.rows[0][0]   # first rows match
    assert out.report.multiquery_agree is False
    assert "row counts differ" in out.divergence


def test_prefix_rule_needs_order_or_limit():
    from app.validator import _prefix_is_meaningful
    ten, one = _result(["v"], [[i] for i in range(10)]), _result(["v"], [[0]])
    ordered, unordered = "SELECT v FROM t ORDER BY v", "SELECT v FROM t"
    sub_max = "SELECT v FROM t WHERE v = (SELECT MIN(v) FROM t)"
    assert _prefix_is_meaningful(ordered, ten, sub_max, one)            # ordered primary
    assert not _prefix_is_meaningful(unordered, ten, sub_max, one)      # coincidence guard
    assert _prefix_is_meaningful(unordered, ten, "SELECT v FROM t LIMIT 1", one)
    # an ordered *alternative* does not license a short, unlimited primary
    assert not _prefix_is_meaningful("SELECT v FROM t WHERE v = 0", one, ordered, ten)
    assert _prefix_is_meaningful("SELECT v FROM t ORDER BY v LIMIT 1", one, ordered, ten)


@pytest.mark.parametrize("alt", ["DELETE FROM orders", "SELEC nonsense", "SELECT nope FROM orders"])
def test_unusable_alt_gives_unknown_agreement(schema, ex, profile, alt):
    report = _v(schema, ex, profile, bt="x", alt=alt).validate(
        "How many orders?", "SELECT COUNT(*) FROM orders")
    assert report.multiquery_agree is None


def test_identical_alt_is_not_independent_evidence(schema, ex, profile):
    sql = "SELECT COUNT(*) FROM orders"
    report = _v(schema, ex, profile, bt="x", alt=sql + ";").validate("How many orders?", sql)
    assert report.multiquery_agree is None


def test_no_executor_means_no_multiquery_and_no_crash(schema):
    report = Validator(_llm("How many orders?", "SELECT 1"), schema).validate(
        "How many orders?", "SELECT COUNT(*) FROM orders")
    assert report.syntax_valid is True
    assert report.multiquery_agree is None


# ---------- schema coverage ----------
def test_coverage_full_when_expected_tables_used(schema):
    v = Validator(FakeLLM(), schema)
    sql = ("SELECT COUNT(*) FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
           "WHERE c.country = 'Canada'")
    assert v.schema_coverage("How many orders came from customers in Canada?", sql) == 1.0


def test_coverage_drops_when_expected_table_missing(schema):
    v = Validator(FakeLLM(), schema)
    assert v.schema_coverage("How many orders came from customers in Canada?",
                             "SELECT COUNT(*) FROM customers WHERE country = 'Canada'") == 0.5


def test_coverage_counts_foreign_key_reference_as_covered(schema):
    v = Validator(FakeLLM(), schema)
    # customers is reached through orders.customer_id without joining it
    assert v.schema_coverage("What did customer 42 order?",
                             "SELECT order_id FROM orders WHERE customer_id = 42") == 1.0


def test_coverage_uses_sample_values(schema):
    v = Validator(FakeLLM(), schema)
    assert v.expected_tables("Total sales in Electronics") >= {"categories"}
    assert v.expected_tables("marketplace volume") == {"orders"}


def test_coverage_with_explicit_expected_tables(schema):
    v = Validator(FakeLLM(), schema)
    assert v.schema_coverage("anything", "SELECT 1 FROM orders",
                             expected_tables=["orders", "products"]) == 0.5


def test_coverage_none_when_nothing_expected(schema):
    assert Validator(FakeLLM(), schema).schema_coverage("hello there", "SELECT 1") is None


# ---------- end to end ----------
def test_validate_accepts_generated_sql_and_precomputed_result(schema, profile):
    gen = GeneratedSQL(sql="SELECT COUNT(*) FROM orders", tables=["orders"])
    result = _result(["count_star()"], [[1500]])
    # no executor: the given result is used for sanity checks
    report = Validator(_llm("How many orders exist?"), schema, profile=profile).validate(
        "How many orders?", gen, result)
    assert report.syntax_valid and report.sanity_flags == []
    assert report.schema_coverage == 1.0


def test_clean_translation_has_no_suspicion(schema, ex, profile):
    report = _v(schema, ex, profile,
                bt="How many orders were placed via the mobile channel in 2024?",
                alt="SELECT COUNT(order_id) FROM orders WHERE channel = 'mobile' "
                    "AND year(order_date) = 2024").validate(
        "How many mobile orders were placed in 2024?",
        "SELECT COUNT(*) FROM orders WHERE channel = 'mobile' "
        "AND order_date >= DATE '2024-01-01' AND order_date < DATE '2025-01-01'")
    assert suspicion_reasons(report) == []
    assert report.multiquery_agree is True and report.schema_coverage == 1.0


def test_suspicion_reasons_name_each_signal():
    report = ValidationReport(syntax_valid=True, backtranslation_score=0.1,
                              multiquery_agree=False, schema_coverage=0.5,
                              sanity_flags=[{"check": "row_explosion", "detail": "x"}])
    signals = {r.split(":", 1)[0] for r in suspicion_reasons(report)}
    assert signals == {"backtranslation", "multiquery", "schema_coverage", "sanity.row_explosion"}


# ---------- planted translations ----------
def _norm(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def test_planted_set_shape():
    assert len(BAD) >= 20
    assert {c.kind for c in BAD} == set(KINDS)
    for kind in KINDS:
        assert sum(c.kind == kind for c in BAD) >= 5, kind
    ids = {c.id for c in PLANTED}
    assert len(ids) == len(PLANTED)
    for c in PLANTED:                      # every bad case has a matching correct one
        partner = next(p for p in PLANTED if p.id == c.pair)
        assert partner.pair == c.id and partner.question == c.question
        assert partner.is_bad != c.is_bad


def test_planted_questions_are_not_golden_questions():
    golden = [_norm(c["question"]) for c in json.loads(GOLDEN_PATH.read_text())]
    golden_sql = {_norm(c["sql"]) for c in json.loads(GOLDEN_PATH.read_text()) if c.get("sql")}
    for c in PLANTED:
        q = set(_norm(c.question).split())
        assert _norm(c.question) not in golden, c.id
        assert _norm(c.sql) not in golden_sql, c.id
        for g in golden:                   # no near-copies either
            gs = set(g.split())
            assert len(q & gs) / len(q | gs) < 0.7, (c.id, g)


def _rows(ex, sql):
    out = ex.run(sql)
    assert out.result is not None, (sql, out.error, out.guardrail.violations)
    return out.result


@pytest.mark.parametrize("case", GOOD, ids=lambda c: c.id)
def test_planted_correct_sql_and_its_alt_agree(ex, case):
    assert compare_results(_rows(ex, case.sql), _rows(ex, case.alt_sql))[0]


@pytest.mark.parametrize("case", BAD, ids=lambda c: c.id)
def test_planted_bad_sql_really_gives_a_different_answer(ex, case):
    good = next(c for c in GOOD if c.id == case.pair)
    assert not compare_results(_rows(ex, case.sql), _rows(ex, good.sql))[0]
    if case.alt_same_mistake:              # the alt repeats the mistake: same wrong answer
        assert compare_results(_rows(ex, case.sql), _rows(ex, case.alt_sql))[0]


def test_planted_detection_and_false_alarm_rates(schema, ex, capsys):
    report = evaluate(schema, ex)
    with capsys.disabled():
        print("\n" + report.render())
    # Floors recorded from the measured run (see the M6 commit message); tighten, don't loosen.
    assert report.detection_rate >= 0.9
    assert report.false_alarm_rate <= 0.1
    for kind, rate in report.detection_by_kind().items():
        assert rate >= 0.8, kind


def test_deterministic_signals_rarely_flag_verified_golden_sql(schema, ex, profile):
    """Held-out false-alarm check: the golden SQL is verified correct and was never used to
    tune the detectors. Only the LLM-free signals run (sanity + coverage). Measured 2/57
    at M6 (lookup_02: "product categories" reads as needing products; date_06: "black
    friday 2024" is read as all of 2024)."""
    v = Validator(FakeLLM(), schema, profile=profile)
    flagged = []
    for c in json.loads(GOLDEN_PATH.read_text()):
        if not c.get("sql"):
            continue
        report = ValidationReport(
            syntax_valid=True, sanity_flags=v.sanity_checks(c["question"], c["sql"],
                                                            _rows(ex, c["sql"])),
            schema_coverage=v.schema_coverage(c["question"], c["sql"]))
        if suspicion_reasons(report):
            flagged.append(c["id"])
    assert len(flagged) <= 2, flagged
