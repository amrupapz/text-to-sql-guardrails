"""M1: seeded e-commerce DB + schema introspection. No LLM or API key needed."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text

from app.schema import Schema, introspect
from scripts.seed_db import seed

TABLES = {"categories", "customers", "products", "orders", "order_items"}


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "shop.duckdb"
    seed(path)
    return path


@pytest.fixture(scope="module")
def engine(db_path):
    eng = create_engine(f"duckdb:///{db_path}")
    yield eng
    eng.dispose()


@pytest.fixture(scope="module")
def schema(engine) -> Schema:
    return introspect(engine)


# ---------- seeding ----------
def test_seed_has_1000_plus_orders(engine):
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM orders")).scalar() >= 1000


def test_seed_is_deterministic(tmp_path):
    a, b = tmp_path / "a.duckdb", tmp_path / "b.duckdb"
    seed(a)
    seed(b)
    q = "SELECT * FROM {} ORDER BY 1"
    for t in TABLES:
        ra = create_engine(f"duckdb:///{a}").connect().execute(text(q.format(t))).fetchall()
        rb = create_engine(f"duckdb:///{b}").connect().execute(text(q.format(t))).fetchall()
        assert ra == rb, t


def test_seed_overwrites_existing_db(db_path, tmp_path):
    p = tmp_path / "again.duckdb"
    seed(p)
    seed(p)  # re-seeding must not fail or duplicate rows
    with create_engine(f"duckdb:///{p}").connect() as c:
        n1 = c.execute(text("SELECT count(*) FROM orders")).scalar()
    with create_engine(f"duckdb:///{db_path}").connect() as c:
        n2 = c.execute(text("SELECT count(*) FROM orders")).scalar()
    assert n1 == n2


def test_seed_referential_integrity(engine):
    with engine.connect() as c:
        orphans = c.execute(text(
            "SELECT count(*) FROM order_items oi LEFT JOIN orders o USING (order_id) "
            "WHERE o.order_id IS NULL")).scalar()
        empty_orders = c.execute(text(
            "SELECT count(*) FROM orders o WHERE NOT EXISTS "
            "(SELECT 1 FROM order_items oi WHERE oi.order_id = o.order_id)")).scalar()
    assert orphans == 0
    assert empty_orders == 0


def test_order_total_matches_line_items(engine):
    """total_amount must be reproducible in SQL from order_items (golden queries rely on it)."""
    with engine.connect() as c:
        mismatches = c.execute(text(
            "SELECT count(*) FROM orders o WHERE total_amount <> ("
            "  SELECT sum(round(quantity * unit_price * (1 - discount), 2)) "
            "  FROM order_items i WHERE i.order_id = o.order_id)")).scalar()
    assert mismatches == 0


# ---------- tables / columns ----------
def test_tables(schema):
    assert set(schema.table_names()) == TABLES


def test_typed_columns(schema):
    orders = schema.table("orders")
    types = {c.name: c.type for c in orders.columns}
    assert types["order_id"] == "INTEGER"
    assert types["order_date"] == "DATE"
    assert types["status"] == "VARCHAR"
    assert types["total_amount"].startswith("DECIMAL")
    assert orders.columns[0].name == "order_id"  # ordinal order kept
    assert orders.column("customer_id").nullable is False


def test_primary_keys(schema):
    assert schema.table("customers").primary_key == ["customer_id"]
    assert schema.table("orders").primary_key == ["order_id"]
    assert schema.table("order_items").primary_key == ["order_item_id"]
    assert schema.table("orders").column("order_id").primary_key is True


def test_foreign_keys(schema):
    fks = {(f.table, tuple(f.columns), f.ref_table, tuple(f.ref_columns))
           for f in schema.foreign_keys()}
    assert fks == {
        ("products", ("category_id",), "categories", ("category_id",)),
        ("orders", ("customer_id",), "customers", ("customer_id",)),
        ("order_items", ("order_id",), "orders", ("order_id",)),
        ("order_items", ("product_id",), "products", ("product_id",)),
    }


def test_row_counts(schema, engine):
    with engine.connect() as c:
        for t in TABLES:
            assert schema.table(t).row_count == c.execute(text(f"SELECT count(*) FROM {t}")).scalar()
    assert schema.table("orders").row_count >= 1000


# ---------- sample values ----------
def test_categorical_samples(schema):
    assert schema.table("orders").column("status").sample_values == [
        "cancelled", "completed", "pending", "refunded"]
    assert schema.table("customers").column("segment").sample_values == [
        "consumer", "corporate", "small_business"]


def test_no_samples_for_high_cardinality_or_non_text(schema):
    customers = schema.table("customers")
    assert customers.column("email").sample_values == []        # high cardinality
    assert customers.column("customer_id").sample_values == []  # not text


def test_sample_threshold_configurable(engine):
    s = introspect(engine, max_distinct=3)
    assert s.table("orders").column("status").sample_values == []
    assert s.table("customers").column("segment").sample_values == [
        "consumer", "corporate", "small_business"]


# ---------- glossary / descriptions ----------
def test_descriptions_and_glossary(schema):
    assert schema.table("orders").description
    assert schema.table("orders").column("total_amount").description
    assert "revenue" in schema.glossary
    assert "completed" in schema.glossary["revenue"].lower()


def test_custom_glossary_overrides(engine):
    s = introspect(engine, glossary={"aov": "Average order value = revenue / completed orders"})
    assert s.glossary == {"aov": "Average order value = revenue / completed orders"}


# ---------- prompt rendering ----------
def test_to_prompt_subset(schema):
    out = schema.to_prompt(only=["orders", "customers"])
    assert "CREATE TABLE orders (" in out
    assert "CREATE TABLE customers (" in out
    assert "CREATE TABLE products" not in out
    assert "CREATE TABLE order_items" not in out
    assert "order_id INTEGER PRIMARY KEY" in out
    assert "customer_id INTEGER NOT NULL REFERENCES customers(customer_id)" in out
    assert "'cancelled', 'completed', 'pending', 'refunded'" in out
    assert "rows" in out  # row count annotation
    # separators sit before the comment, never swallowed by it
    assert not any(line.rstrip().endswith(",") and "--" in line for line in out.splitlines())
    assert "status VARCHAR NOT NULL,  -- " in out
    # tables are rendered in the order requested
    assert out.index("CREATE TABLE orders") < out.index("CREATE TABLE customers")


def test_to_prompt_hides_fk_to_excluded_table(schema):
    out = schema.to_prompt(only=["orders"])
    # FK target not in subset: still shown so the model knows the join exists
    assert "REFERENCES customers(customer_id)" in out


def test_to_prompt_all_tables_and_glossary(schema):
    out = schema.to_prompt()
    for t in TABLES:
        assert f"CREATE TABLE {t} (" in out
    assert "-- Glossary" in out and "revenue" in out
    assert "-- Glossary" not in schema.to_prompt(glossary=False)


def test_to_prompt_unknown_table_raises(schema):
    with pytest.raises(KeyError):
        schema.to_prompt(only=["nope"])


def test_schema_json_roundtrip(schema):
    assert Schema.model_validate_json(schema.model_dump_json()) == schema


# ---------- data coverage + lookup values ----------
def test_date_columns_get_value_range(schema, engine):
    with engine.connect() as conn:
        lo, hi = conn.execute(text("SELECT MIN(order_date), MAX(order_date) FROM orders")).one()
    assert schema.table("orders").column("order_date").value_range == [str(lo), str(hi)]
    assert schema.table("customers").column("signup_date").value_range
    assert schema.table("orders").column("status").value_range == []   # not a date


def test_prompt_shows_data_coverage(schema):
    lo, hi = schema.table("orders").column("order_date").value_range
    out = schema.to_prompt(only=["orders"])
    assert out.startswith("-- Data coverage")
    assert f"-- orders.order_date: {lo} to {hi}" in out
    assert f"data from {lo} to {hi}" in out
    assert "signup_date" not in out                 # coverage follows `only`
    assert schema.data_coverage(only=["categories"]) == {}


def test_lookup_values_hold_names_but_not_emails(schema, engine):
    lv = schema.lookup_values
    with engine.connect() as conn:
        n_products = conn.execute(text("SELECT COUNT(DISTINCT name) FROM products")).scalar_one()
    assert len(lv["products.name"]) == n_products
    assert "customers.city" in lv and "customers.last_name" in lv
    assert "customers.email" not in lv              # address-like column skipped
    assert not any(k.endswith(("_id", "date")) for k in lv)


def test_lookup_values_threshold(engine):
    s = introspect(engine, max_lookup_values=10)
    assert "products.name" not in s.lookup_values   # more than 10 distinct names
    assert "orders.status" in s.lookup_values
    assert introspect(engine, max_lookup_values=0).lookup_values == {}


def test_glossary_defines_purchase_and_order_verbs(schema):
    g = schema.glossary
    assert "completed" in g["bought / purchased / sold"]
    assert "any status" in g["ordered / placed (an order)"]
    assert "is_active" in g["we sell / currently sell"]
    assert "-- bought / purchased / sold:" in schema.to_prompt()
