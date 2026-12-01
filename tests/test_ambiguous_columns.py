"""Unqualified columns that more than one joined table has: detected, sent back to
the model once, and in agreement with DuckDB's own binder. No LLM needed."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from app.contracts import Clarification, GeneratedSQL
from app.generator import (
    DEFAULT_FEW_SHOTS,
    GenerationError,
    Generator,
    LLMAnswer,
    SQLCheckError,
    check_ambiguous_columns,
)
from app.llm import FakeLLM
from app.schema import Schema, introspect
from scripts.seed_db import seed

ROOT = Path(__file__).resolve().parents[1]
DEV_FILES = ("dev.json", "dev2.json", "dev3.json", "dev4.json")

AMBIGUOUS = {
    "select_list": "SELECT product_id, name FROM products p "
                   "JOIN categories c ON p.category_id = c.category_id WHERE c.name = 'Toys'",
    "where": "SELECT p.name FROM products p JOIN categories c "
             "ON p.category_id = c.category_id WHERE name = 'Toys'",
    "group_by": "SELECT customer_id, COUNT(*) FROM orders o "
                "JOIN customers c ON c.customer_id = o.customer_id GROUP BY customer_id",
    "self_join": "SELECT name FROM products a JOIN products b ON a.product_id = b.product_id",
    "cte_and_table": "WITH t AS (SELECT product_id, 1 AS name FROM products) "
                     "SELECT name FROM t JOIN products p USING (product_id)",
    "order_by_non_alias": "SELECT p.name AS pname FROM products p "
                          "JOIN categories c ON p.category_id = c.category_id ORDER BY name",
}
UNAMBIGUOUS = {
    "qualified": "SELECT p.product_id, p.name FROM products p "
                 "JOIN categories c ON p.category_id = c.category_id",
    "unique_column": "SELECT product_id, price FROM products p "
                     "JOIN categories c ON p.category_id = c.category_id",
    "output_alias_in_order_by": "SELECT c.name, COUNT(*) AS n FROM products p JOIN categories c "
                                "ON p.category_id = c.category_id GROUP BY c.name ORDER BY n",
    "alias_shadows_column_in_order_by": "SELECT c.name AS name FROM products p JOIN categories c "
                                        "ON p.category_id = c.category_id ORDER BY name",
    "using_join": "SELECT customer_id, COUNT(*) FROM orders "
                  "JOIN customers USING (customer_id) GROUP BY customer_id",
    "correlated_subquery": "SELECT name FROM products p WHERE EXISTS (SELECT 1 FROM order_items "
                           "oi WHERE oi.product_id = p.product_id)",
    "single_table": "SELECT name FROM products",
    "unknown_table": "SELECT name FROM mystery m JOIN other o ON m.id = o.id",
}


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    return seed(tmp_path_factory.mktemp("amb") / "shop.duckdb")


@pytest.fixture(scope="module")
def schema(db_path) -> Schema:
    return introspect(f"duckdb:///{db_path}")


@pytest.mark.parametrize("sql", AMBIGUOUS.values(), ids=AMBIGUOUS.keys())
def test_flags_ambiguous(sql, schema):
    with pytest.raises(SQLCheckError, match="is ambiguous"):
        check_ambiguous_columns(sql, schema)


@pytest.mark.parametrize("sql", UNAMBIGUOUS.values(), ids=UNAMBIGUOUS.keys())
def test_accepts_unambiguous(sql, schema):
    check_ambiguous_columns(sql, schema)


def test_message_names_column_tables_and_fix(schema):
    with pytest.raises(SQLCheckError) as e:
        check_ambiguous_columns(AMBIGUOUS["select_list"], schema)
    msg = str(e.value)
    assert "'name'" in msg and "categories (alias c)" in msg and "products (alias p)" in msg
    assert "Qualify" in msg
    assert "product_id" not in msg   # only in products here, so not ambiguous


def _known_good_sql() -> list[str]:
    out = [c["sql"] for f in DEV_FILES for c in json.loads((ROOT / "eval" / f).read_text())]
    out += [s.sql for s in DEFAULT_FEW_SHOTS if s.sql]
    out += [i.example_sql for s in DEFAULT_FEW_SHOTS for i in s.interpretations]
    return out


def test_agrees_with_duckdb_binder(db_path, schema):
    """Whatever the check accepts, DuckDB binds; whatever it rejects, DuckDB rejects."""
    con = duckdb.connect(str(db_path), read_only=True)
    queries = _known_good_sql() + list(AMBIGUOUS.values()) + [
        q for k, q in UNAMBIGUOUS.items() if k != "unknown_table"]
    disagreements = []
    for q in queries:
        try:
            check_ambiguous_columns(q, schema)
            ours = True
        except SQLCheckError:
            ours = False
        try:
            con.execute("EXPLAIN " + q)
            theirs = True
        except duckdb.Error:
            theirs = False
        if ours != theirs:
            disagreements.append(q)
    con.close()
    assert disagreements == []


# ---------- wired into the generator ----------
def test_generator_retries_once_with_the_error(schema):
    fixed = ("SELECT p.product_id, p.name FROM products p "
             "JOIN categories c ON p.category_id = c.category_id WHERE c.name = 'Toys'")
    fake = FakeLLM().queue_model(LLMAnswer(kind="sql", sql=AMBIGUOUS["select_list"]),
                                 LLMAnswer(kind="sql", sql=fixed))
    out = Generator(fake, schema).generate("which toys do we have")
    assert isinstance(out, GeneratedSQL) and out.sql == fixed
    assert len(fake.calls) == 2
    retry = fake.calls[1]["user"]
    assert "rejected" in retry and "column 'name' is ambiguous" in retry
    assert AMBIGUOUS["select_list"] in retry      # the model sees its own SQL


def test_generator_gives_up_if_still_ambiguous(schema):
    fake = FakeLLM().queue_model(*[LLMAnswer(kind="sql", sql=AMBIGUOUS["where"])] * 2)
    with pytest.raises(GenerationError, match="ambiguous"):
        Generator(fake, schema, max_retries=1).generate("q")
    assert len(fake.calls) == 2


def test_generator_checks_clarification_sql(schema):
    ok = "SELECT p.name FROM products p JOIN categories c ON p.category_id = c.category_id"
    bad = LLMAnswer(kind="clarification", reason="r", interpretations=[
        {"label": "a", "example_sql": AMBIGUOUS["select_list"]}, {"label": "b", "example_sql": ok}])
    good = LLMAnswer(kind="clarification", reason="r", interpretations=[
        {"label": "a", "example_sql": ok + " WHERE c.name = 'Toys'"},
        {"label": "b", "example_sql": ok}])
    fake = FakeLLM().queue_model(bad, good)
    assert isinstance(Generator(fake, schema).generate("q"), Clarification)
    assert len(fake.calls) == 2


def test_unambiguous_answer_needs_no_retry(schema):
    fake = FakeLLM().queue_model(LLMAnswer(kind="sql", sql=UNAMBIGUOUS["qualified"]))
    Generator(fake, schema).generate("q")
    assert len(fake.calls) == 1
