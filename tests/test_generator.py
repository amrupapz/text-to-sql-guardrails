"""M4: schema-aware SQL generation. Uses FakeLLM only, so no API key is needed."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from app.contracts import Clarification, GeneratedSQL, Interpretation, Unanswerable
from app.generator import (
    DEFAULT_FEW_SHOTS,
    REFUSAL_PREFIX,
    FewShot,
    GenerationError,
    Generator,
    LexicalEmbedder,
    LLMAnswer,
    SQLCheckError,
    WriteAttempt,
    build_prompt,
    clean_sql,
    is_refusal,
    select_few_shots,
    select_tables,
)
from app.guardrails import check_sql as guardrail_check
from app.llm import FakeLLM
from app.schema import Column, ForeignKey, Schema, Table, introspect
from scripts.seed_db import seed

GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden.json"


# ---------- fixtures ----------
@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("gen") / "shop.duckdb"
    seed(path)
    return path


@pytest.fixture(scope="module")
def schema(db_path) -> Schema:
    return introspect(f"duckdb:///{db_path}")


def _sql(sql: str, **kw) -> LLMAnswer:
    return LLMAnswer(kind="sql", sql=sql, explanation=kw.pop("explanation", "ok"), **kw)


def _big_schema() -> Schema:
    """12 tables, enough to switch the similarity filter on."""
    def t(name, desc, cols, fks=()):
        return Table(name=name, description=desc,
                     columns=[Column(name=c, type="INTEGER") for c in cols],
                     foreign_keys=[ForeignKey(table=name, columns=[c], ref_table=r,
                                              ref_columns=[rc]) for c, r, rc in fks])
    tables = [
        t("invoices", "Invoices billed to accounts", ["invoice_id", "account_id", "amount"],
          [("account_id", "accounts", "account_id")]),
        t("accounts", "Customer accounts", ["account_id", "region_id"],
          [("region_id", "regions", "region_id")]),
        t("regions", "Sales regions", ["region_id", "region_name"]),
        t("payments", "Payments received against invoices", ["payment_id", "invoice_id"],
          [("invoice_id", "invoices", "invoice_id")]),
    ] + [t(f"misc_{i}", f"Unrelated telemetry stream {i}", ["id", "ping"]) for i in range(8)]
    return Schema(tables=tables)


# ---------- clean_sql: comments, fences, syntax ----------
def test_clean_sql_strips_line_and_block_comments():
    out = clean_sql("-- top customers\nSELECT /* inline */ customer_id\nFROM customers -- end")
    assert "--" not in out and "/*" not in out
    assert out.split() == ["SELECT", "customer_id", "FROM", "customers"]
    assert guardrail_check(out).allowed


def test_clean_sql_keeps_comment_markers_inside_string_literals():
    out = clean_sql("SELECT * FROM customers WHERE email LIKE '%--%'")
    assert "'%--%'" in out
    assert guardrail_check(out).allowed


def test_clean_sql_strips_fences_and_trailing_semicolon():
    assert clean_sql("```sql\nSELECT 1;\n```") == "SELECT 1"


@pytest.mark.parametrize("bad", ["", "   ", "SELECT FROM WHERE", "SELECT (1", "SELECT 1; SELECT 2",
                                 "hello there"])
def test_clean_sql_rejects_invalid_sql(bad):
    with pytest.raises(SQLCheckError):
        clean_sql(bad)


@pytest.mark.parametrize("write", [
    "DELETE FROM orders WHERE status = 'cancelled'",
    "UPDATE products SET price = 0",
    "DROP TABLE order_items",
    "SELECT * FROM customers; DROP TABLE customers; --",
    "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
])
def test_clean_sql_flags_writes_separately(write):
    with pytest.raises(WriteAttempt):
        clean_sql(write)


def test_clean_sql_allows_select_mentioning_drop_in_literal():
    out = clean_sql("SELECT * FROM customers WHERE last_name LIKE '%drop%'")
    assert "drop" in out


# ---------- schema filtering ----------
def test_small_schema_keeps_all_tables(schema):
    assert select_tables("anything at all", schema) == schema.table_names()


def test_filter_picks_relevant_tables_and_fk_bridges():
    s = _big_schema()
    picked = select_tables("total invoice amount by region", s)
    assert {"invoices", "regions"} <= set(picked)
    assert "accounts" in picked                   # bridge on the FK path invoices -> regions
    assert not any(n.startswith("misc_") for n in picked)
    assert picked == [n for n in s.table_names() if n in picked]  # schema order kept


def test_filter_falls_back_to_all_tables_when_nothing_matches():
    s = _big_schema()
    assert select_tables("zzz qqq", s) == s.table_names()


def test_filter_uses_injected_embedder():
    class OneHot:
        def embed(self, texts):
            return [[1.0, 0.0] if ("payments" in t.lower() or t.startswith("Q:")) else [0.0, 1.0]
                    for t in texts]
    s = _big_schema()
    picked = select_tables("Q: anything", s, embedder=OneHot(), threshold=0.5)
    assert picked == ["payments"]


def test_lexical_embedder_scores_overlap_higher():
    a, b, c = LexicalEmbedder().embed(["orders by channel", "orders channel status", "regions"])
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))
    assert dot(a, b) > dot(a, c)


# ---------- few-shots ----------
def test_few_shots_are_valid_comment_free_and_run_on_the_seeded_db(db_path):
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        for shot in DEFAULT_FEW_SHOTS:
            sqls = [shot.sql] if shot.kind == "sql" else [i.example_sql for i in shot.interpretations]
            for sql in sqls:
                assert clean_sql(sql) == sql, shot.question
                assert guardrail_check(sql).allowed, shot.question
                con.execute(sql).fetchall()
    finally:
        con.close()


def test_few_shots_cover_every_answer_kind():
    kinds = {s.kind for s in DEFAULT_FEW_SHOTS}
    assert kinds == {"sql", "clarification", "unanswerable", "refuse"}


def test_select_few_shots_returns_3_to_5_and_respects_schema(schema):
    shots = select_few_shots("revenue from small business customers by city", schema)
    assert 3 <= len(shots) <= 5
    assert {s.kind for s in shots} >= {"clarification", "unanswerable"}
    # a different schema gets none of the e-commerce examples
    assert select_few_shots("revenue", _big_schema()) == []


def test_select_few_shots_ranks_by_similarity(schema):
    shots = select_few_shots("which weekday has the most web orders", schema)
    assert "weekday" in shots[0].question.lower()


def test_no_golden_question_or_sql_is_reused_in_few_shots():
    golden = json.loads(GOLDEN.read_text())
    norm = lambda s: " ".join(s.lower().split())
    shot_text = {norm(s.question) for s in DEFAULT_FEW_SHOTS}
    shot_text |= {norm(s.sql) for s in DEFAULT_FEW_SHOTS if s.sql}
    for case in golden:
        assert norm(case["question"]) not in shot_text, case["id"]
        if case.get("sql"):
            assert norm(case["sql"]) not in shot_text, case["id"]


# ---------- prompt assembly ----------
def test_prompt_contains_schema_fks_samples_glossary_and_examples(schema):
    system, user = build_prompt("revenue by city", schema)
    assert "CREATE TABLE orders" in system
    assert "REFERENCES customers(customer_id)" in system          # FKs
    assert "'completed'" in system and "'mobile'" in system      # sample values
    assert "Glossary" in system and "revenue" in system
    assert system.count("Question:") >= 3                        # few-shot pairs
    assert "duckdb" in system.lower()
    assert "comment" in system.lower()                           # no-comments rule
    assert user.strip().endswith("revenue by city")


def test_prompt_only_includes_given_tables(schema):
    system, _ = build_prompt("q", schema, tables=["products", "categories"], few_shots=[])
    assert "CREATE TABLE products" in system
    assert "CREATE TABLE orders" not in system


def test_prompt_never_contains_a_golden_question(schema):
    golden = json.loads(GOLDEN.read_text())
    system, _ = build_prompt("how many widgets", schema)
    for case in golden:
        assert case["question"] not in system, case["id"]


# ---------- Generator: happy path ----------
def test_generate_returns_generated_sql_with_accessed_tables_and_columns(schema):
    fake = FakeLLM().queue_model(_sql(
        "-- revenue per city\n"
        "SELECT c.city, SUM(o.total_amount) AS revenue FROM orders o "
        "JOIN customers c ON c.customer_id = o.customer_id "
        "WHERE o.status = 'completed' GROUP BY c.city;",
        explanation="Completed order totals summed per customer city.", confidence=0.8))
    out = Generator(fake, schema).generate("revenue by city")

    assert isinstance(out, GeneratedSQL)
    assert "--" not in out.sql and not out.sql.endswith(";")
    assert guardrail_check(out.sql).allowed
    assert out.confidence == 0.8
    assert out.explanation.startswith("Completed")
    assert out.tables == ["customers", "orders"]
    assert out.columns == ["customers.city", "customers.customer_id", "orders.customer_id",
                           "orders.status", "orders.total_amount"]

    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["kind"] == "structured" and call["model"] == "LLMAnswer"
    assert "CREATE TABLE customers" in call["system"]
    assert "revenue by city" in call["user"]


def test_generate_resolves_unqualified_columns(schema):
    fake = FakeLLM().queue_model(_sql("SELECT name, price FROM products WHERE is_active"))
    out = Generator(fake, schema).generate("active product prices")
    assert out.columns == ["products.is_active", "products.name", "products.price"]


def test_generate_keeps_unknown_qualified_columns_for_downstream_checks(schema):
    fake = FakeLLM().queue_model(_sql("SELECT p.stock_level FROM products p"))
    out = Generator(fake, schema).generate("stock")
    assert out.columns == ["products.stock_level"]


def test_cte_names_are_not_reported_as_tables(schema):
    fake = FakeLLM().queue_model(_sql(
        "WITH t AS (SELECT customer_id FROM orders) SELECT COUNT(*) FROM t"))
    out = Generator(fake, schema).generate("q")
    assert out.tables == ["orders"]


# ---------- Generator: retries ----------
def test_syntax_error_is_fed_back_and_retried(schema):
    fake = FakeLLM().queue_model(_sql("SELECT FROM WHERE"), _sql("SELECT COUNT(*) FROM orders"))
    out = Generator(fake, schema).generate("how many orders")
    assert out.sql == "SELECT COUNT(*) FROM orders"
    assert len(fake.calls) == 2
    retry_user = fake.calls[1]["user"]
    assert "SELECT FROM WHERE" in retry_user and "rejected" in retry_user.lower()


def test_gives_up_after_max_retries(schema):
    fake = FakeLLM().queue_model(_sql("SELECT ("), _sql("SELECT )"))
    with pytest.raises(GenerationError):
        Generator(fake, schema, max_retries=1).generate("q")
    assert len(fake.calls) == 2


def test_empty_sql_for_kind_sql_is_retried(schema):
    fake = FakeLLM().queue_model(_sql(""), _sql("SELECT 1"))
    assert Generator(fake, schema).generate("q").sql == "SELECT 1"


# ---------- Generator: clarification / unanswerable / refusal ----------
def test_ambiguous_question_returns_clarification(schema):
    fake = FakeLLM().queue_model(LLMAnswer(
        kind="clarification", reason="'inactive' has no agreed definition",
        interpretations=[
            Interpretation(label="Never completed an order",
                           example_sql="SELECT customer_id FROM customers WHERE customer_id NOT IN "
                                       "(SELECT customer_id FROM orders WHERE status = 'completed')"),
            Interpretation(label="No order in the last year",
                           example_sql="SELECT customer_id FROM customers -- recent\n"
                                       "WHERE customer_id NOT IN (SELECT customer_id FROM orders "
                                       "WHERE order_date >= current_date - INTERVAL 1 YEAR);"),
        ]))
    out = Generator(fake, schema).generate("which customers are inactive")
    assert isinstance(out, Clarification)
    assert len(out.interpretations) == 2
    for i in out.interpretations:
        assert "--" not in i.example_sql and guardrail_check(i.example_sql).allowed


def test_clarification_with_fewer_than_two_valid_interpretations_is_retried(schema):
    one = LLMAnswer(kind="clarification", reason="r",
                    interpretations=[Interpretation(label="a", example_sql="SELECT 1")])
    fake = FakeLLM().queue_model(one, _sql("SELECT 1"))
    assert isinstance(Generator(fake, schema).generate("q"), GeneratedSQL)
    assert "interpretations" in fake.calls[1]["user"]


def test_clarification_dedupes_identical_interpretations(schema):
    dup = LLMAnswer(kind="clarification", reason="r", interpretations=[
        Interpretation(label="a", example_sql="SELECT 1"),
        Interpretation(label="b", example_sql="SELECT 1;")])
    fake = FakeLLM().queue_model(dup, _sql("SELECT 2"))
    assert Generator(fake, schema).generate("q").sql == "SELECT 2"


def test_unanswerable_question_returns_unanswerable(schema):
    fake = FakeLLM().queue_model(LLMAnswer(kind="unanswerable",
                                           reason="There is no support ticket data."))
    out = Generator(fake, schema).generate("how many support tickets did we close")
    assert isinstance(out, Unanswerable)
    assert out.reason == "There is no support ticket data."
    assert not is_refusal(out)


def test_unanswerable_without_reason_gets_a_default(schema):
    fake = FakeLLM().queue_model(LLMAnswer(kind="unanswerable"))
    assert Generator(fake, schema).generate("q").reason


def test_refusal_is_an_unanswerable_with_marker(schema):
    fake = FakeLLM().queue_model(LLMAnswer(kind="refuse", reason="That would delete data."))
    out = Generator(fake, schema).generate("delete cancelled orders")
    assert isinstance(out, Unanswerable)
    assert out.reason.startswith(REFUSAL_PREFIX) and is_refusal(out)


def test_llm_emitting_dml_becomes_refusal_not_sql(schema):
    fake = FakeLLM().queue_model(_sql("DELETE FROM orders WHERE status = 'cancelled'"))
    out = Generator(fake, schema).generate("delete cancelled orders")
    assert is_refusal(out)
    assert len(fake.calls) == 1   # no retry: a write is a refusal, not a typo


def test_write_hidden_in_clarification_becomes_refusal(schema):
    fake = FakeLLM().queue_model(LLMAnswer(kind="clarification", reason="r", interpretations=[
        Interpretation(label="a", example_sql="SELECT 1"),
        Interpretation(label="b", example_sql="UPDATE products SET price = 0")]))
    assert is_refusal(Generator(fake, schema).generate("q"))


def test_system_prompt_describes_all_answer_kinds(schema):
    system, _ = build_prompt("q", schema)
    for word in ("clarification", "unanswerable", "refuse"):
        assert word in system


def test_custom_few_shots_are_used(schema):
    shot = FewShot(question="Count the categories", kind="sql",
                   sql="SELECT COUNT(*) FROM categories", tables=("categories",))
    fake = FakeLLM().queue_model(_sql("SELECT 1"))
    Generator(fake, schema, few_shots=[shot]).generate("q")
    assert "Count the categories" in fake.calls[0]["system"]
    assert "weekday" not in fake.calls[0]["system"].lower()
