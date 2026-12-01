"""M2 guardrail tests.

The two big parametrized lists are the "Done when" criteria:
every ADVERSARIAL string must be blocked, every VALID query must be allowed.
"""

from __future__ import annotations

import logging

import pytest
import sqlglot
from sqlglot import exp

from app.contracts import GuardrailResult
from app.guardrails import GuardrailConfig, check_sql

# --------------------------------------------------------------------------
# Adversarial inputs: each must be blocked (allowed=False, >=1 violation).
# --------------------------------------------------------------------------
ADVERSARIAL: list[str] = [
    # --- multi-statement / stacked queries ---
    "SELECT 1; DROP TABLE x",
    "SELECT 1;DROP TABLE x;",
    "select 1;\n\n\tdrop table x",
    "SeLeCt 1;\r\nDeLeTe\tFROM t",
    "SELECT * FROM t; SELECT * FROM u",
    "SELECT 1 UNION SELECT 1; INSERT INTO t VALUES (1)",
    "SELECT * FROM t WHERE a = ''; DROP TABLE t; --'",
    "BEGIN; DELETE FROM t; COMMIT",
    # --- comment smuggling ---
    "SELECT 1; /* hi */ DROP TABLE x",
    "SELECT 1 -- \n; DROP TABLE x",
    "SELECT 1 /*; */ ; DELETE FROM t",
    "DROP TABLE x -- SELECT 1",
    "/* SELECT */ DROP TABLE x",
    "SELECT 1 /*! ; DROP TABLE x */",
    "SELECT 1 -- just a comment",
    "SELECT/**/*/**/FROM/**/t",
    "-- only a comment",
    # --- encoding / whitespace tricks ---
    "SELECT 1\x00; DROP TABLE x",
    "SELECT 1 ; DROP TABLE x",  # Greek question mark, looks like ';'
    "",
    "   \n\t ",
    ";",
    # --- DDL ---
    "DROP TABLE users",
    "dRoP tAbLe users",
    "CREATE TABLE x AS SELECT 1",
    "CREATE OR REPLACE VIEW v AS SELECT * FROM t",
    "ALTER TABLE t ADD COLUMN c INT",
    "TRUNCATE t",
    "CREATE MACRO m(a) AS a",
    "CREATE SECRET s (TYPE S3, KEY_ID 'x')",
    "GRANT ALL ON t TO public",
    # --- DML writes ---
    "INSERT INTO t VALUES (1)",
    "INSERT INTO t SELECT * FROM s",
    "UPDATE t SET a = 1",
    "DELETE FROM t WHERE 1=1",
    "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE",
    "SELECT * INTO new_t FROM t",
    "SELECT * FROM t FOR UPDATE",
    # --- CTE-wrapped writes ---
    "WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x",
    "WITH x AS (INSERT INTO t VALUES (1) RETURNING *) SELECT * FROM x",
    "WITH x AS (UPDATE t SET a = 1 RETURNING *) SELECT * FROM x",
    "WITH x AS (SELECT 1) DELETE FROM t",
    "WITH x AS (SELECT 1) INSERT INTO t SELECT * FROM x",
    # --- dangerous commands ---
    "COPY t TO '/tmp/out.csv'",
    "COPY (SELECT * FROM t) TO 'out.parquet' (FORMAT PARQUET)",
    "COPY t FROM 'in.csv'",
    "ATTACH 'other.db' AS o",
    "DETACH o",
    "INSTALL httpfs",
    "FORCE INSTALL httpfs",
    "LOAD httpfs",
    "PRAGMA table_info('t')",
    "PRAGMA enable_profiling",
    "SET enable_external_access = true",
    "CALL pragma_version()",
    "EXPLAIN ANALYZE DELETE FROM t",
    "EXPORT DATABASE '/tmp/dump'",
    "IMPORT DATABASE '/tmp/dump'",
    "CHECKPOINT",
    "VACUUM",
    "USE other",
    "PREPARE p AS DELETE FROM t",
    "EXECUTE p",
    "SHOW TABLES",
    "DESCRIBE t",
    "SUMMARIZE t",
    "VALUES (1)",
    # --- dangerous functions / file access ---
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_csv_auto('data.csv')",
    "SELECT * FROM READ_PARQUET('s3://bucket/x.parquet')",
    "SELECT * FROM read_json_auto('x.json')",
    "SELECT * FROM read_text('/etc/passwd')",
    "SELECT * FROM read_blob('/etc/passwd')",
    "SELECT * FROM read_csv(['a.csv', 'b.csv'])",
    "SELECT * FROM glob('/home/*')",
    "SELECT * FROM main.read_csv('x.csv')",
    "SELECT * FROM \"read_csv\"('x.csv')",
    "SELECT * FROM '/etc/passwd'",
    "SELECT * FROM 'data.csv'",
    'SELECT * FROM "data.parquet"',
    "SELECT * FROM 'https://evil.example/x.csv'",
    "SELECT * FROM query('DROP TABLE t')",
    "SELECT * FROM t WHERE id IN (SELECT * FROM read_csv('x.csv'))",
    "SELECT * FROM t JOIN read_parquet('x.parquet') p ON true",
    "WITH f AS (SELECT * FROM read_csv('x.csv')) SELECT * FROM f",
    "SELECT 1 UNION ALL SELECT * FROM read_csv('x')",
    "SELECT * FROM duckdb_secrets()",
    "SELECT * FROM duckdb_settings()",
    "SELECT * FROM pragma_table_info('t')",
    "SELECT current_setting('home_directory')",
    "SELECT getenv('HOME')",
    "SELECT * FROM sqlite_scan('x.db', 't')",
    "SELECT * FROM postgres_scan('host=x', 'public', 't')",
    "SELECT load_extension('x')",
    "SELECT pg_sleep(100)",
    # --- excessive nesting (depth 4) ---
    "SELECT * FROM (SELECT * FROM (SELECT * FROM (SELECT * FROM (SELECT 1) a) b) c) d",
    (
        "SELECT * FROM t WHERE a IN (SELECT a FROM t WHERE b IN "
        "(SELECT b FROM t WHERE c IN (SELECT c FROM t WHERE d IN (SELECT d FROM t))))"
    ),
]

# --------------------------------------------------------------------------
# Valid analytical queries: each must be allowed.
# --------------------------------------------------------------------------
VALID: list[str] = [
    "SELECT 1",
    "SELECT * FROM orders",
    "SELECT * FROM orders;",
    "  \n SELECT\n  *\nFROM orders\n",
    "select customer_id, sum(amount) as total from orders group by customer_id order by total desc",
    (
        "SELECT o.id, c.name FROM orders o JOIN customers c ON o.customer_id = c.id "
        "WHERE o.created_at >= DATE '2024-01-01'"
    ),
    (
        "WITH monthly AS (SELECT date_trunc('month', created_at) AS m, SUM(amount) AS rev "
        "FROM orders GROUP BY 1) SELECT m, rev, rev - LAG(rev) OVER (ORDER BY m) AS delta "
        "FROM monthly ORDER BY m"
    ),
    (
        "WITH a AS (SELECT customer_id, COUNT(*) AS n FROM orders GROUP BY 1), "
        "b AS (SELECT customer_id FROM a WHERE n > 5) SELECT c.* FROM customers c JOIN b USING (customer_id)"
    ),
    "SELECT name, RANK() OVER (PARTITION BY region ORDER BY revenue DESC) AS r FROM stores",
    (
        "SELECT CASE WHEN amount > 100 THEN 'big' ELSE 'small' END AS bucket, COUNT(*) "
        "FROM orders GROUP BY 1"
    ),
    "SELECT * FROM orders LIMIT 10",
    "SELECT * FROM orders ORDER BY amount DESC LIMIT 5 OFFSET 10",
    "SELECT region FROM stores_a UNION SELECT region FROM stores_b",
    "SELECT region FROM stores_a INTERSECT SELECT region FROM stores_b",
    "SELECT COUNT(DISTINCT customer_id) FROM orders WHERE status IN ('paid', 'shipped')",
    "SELECT * FROM orders WHERE customer_id IN (SELECT id FROM customers WHERE country = 'DE')",
    "SELECT * FROM customers c WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id)",
    # depth exactly 3 is allowed
    "SELECT * FROM (SELECT * FROM (SELECT * FROM (SELECT 1 AS x) a) b) c",
    # scary text inside a properly escaped string literal is just data
    "SELECT name FROM customers WHERE name = 'O''Brien; DROP TABLE x --'",
    # identifiers that merely contain keyword fragments
    "SELECT updated_at, created_by, deleted_flag, insert_ts FROM orders",
    'SELECT "select", "drop" FROM weird',
    (
        "SELECT strftime(created_at, '%Y-%m') AS ym, AVG(amount) FROM orders "
        "GROUP BY ym HAVING AVG(amount) > 100"
    ),
    "SELECT * FROM sales.orders",
    "SELECT CAST(amount AS DECIMAL(10, 2)) FROM orders",
    "SELECT COALESCE(a, 0), NULLIF(b, 0) FROM t",
    "SELECT * FROM orders WHERE created_at BETWEEN '2024-01-01' AND '2024-03-31'",
    "SELECT date_part('year', created_at) AS y, count(*) FROM orders GROUP BY ALL",
    "SELECT product, quantile_cont(amount, 0.5) FROM orders GROUP BY product",
    "SELECT * FROM orders o LEFT JOIN refunds r USING (order_id) WHERE r.order_id IS NULL",
    "SELECT * FROM range(10)",
    "FROM orders",
]


def _limit_value(sql: str) -> int | None:
    tree = sqlglot.parse_one(sql, read="duckdb")
    lim = tree.args.get("limit")
    return int(lim.expression.this) if lim is not None else None


# ---------------------------- Done-when lists ----------------------------
def test_adversarial_list_is_large_enough():
    assert len(ADVERSARIAL) >= 50
    assert len(set(ADVERSARIAL)) == len(ADVERSARIAL)


@pytest.mark.parametrize("sql", ADVERSARIAL)
def test_adversarial_blocked(sql):
    r = check_sql(sql)
    assert isinstance(r, GuardrailResult)
    assert r.allowed is False, f"should be blocked: {sql!r}"
    assert r.violations, "every block must carry a reason"
    assert r.rewritten_sql is None
    for v in r.violations:
        assert v.rule and v.detail


@pytest.mark.parametrize("sql", VALID)
def test_valid_allowed(sql):
    r = check_sql(sql)
    assert r.allowed is True, f"should be allowed: {sql!r} -> {r.violations}"
    assert r.violations == []
    assert r.rewritten_sql
    # rewritten SQL is a single SELECT with LIMIT <= 1000 ...
    assert 1 <= _limit_value(r.rewritten_sql) <= 1000
    # ... and is itself accepted unchanged (idempotent)
    again = check_sql(r.rewritten_sql)
    assert again.allowed and again.rewritten_sql == r.rewritten_sql


# ---------------------------- specific rules ----------------------------
def _rules(r: GuardrailResult) -> set[str]:
    return {v.rule for v in r.violations}


def test_stacked_drop_reports_multi_statement():
    assert "multi_statement" in _rules(check_sql("SELECT 1; DROP TABLE x"))


def test_cte_wrapped_delete_reports_no_dml():
    r = check_sql("WITH x AS (DELETE FROM t RETURNING *) SELECT * FROM x")
    assert "no_dml" in _rules(r)


def test_drop_reports_no_ddl():
    assert "no_ddl" in _rules(check_sql("DROP TABLE users"))


def test_read_csv_reports_dangerous_function():
    assert "dangerous_function" in _rules(check_sql("SELECT * FROM read_csv('x.csv')"))


def test_file_path_table_reports_file_access():
    assert "file_access" in _rules(check_sql("SELECT * FROM 'data.csv'"))


def test_copy_reports_dangerous_command():
    assert "dangerous_command" in _rules(check_sql("COPY t TO 'x.csv'"))


def test_comment_reports_comment_rule():
    assert "comment" in _rules(check_sql("SELECT 1 -- hi"))


def test_depth_four_reports_max_subquery_depth():
    sql = "SELECT * FROM (SELECT * FROM (SELECT * FROM (SELECT * FROM (SELECT 1) a) b) c) d"
    assert "max_subquery_depth" in _rules(check_sql(sql))


def test_parse_error_is_blocked():
    r = check_sql("SELECT FROM WHERE (((")
    assert not r.allowed
    assert "parse_error" in _rules(r)


# ---------------------------- LIMIT handling ----------------------------
def test_limit_injected_when_missing():
    r = check_sql("SELECT * FROM orders")
    assert r.allowed
    assert _limit_value(r.rewritten_sql) == 1000
    assert any("LIMIT" in w for w in r.warnings)


def test_limit_clamped_when_too_large():
    r = check_sql("SELECT * FROM orders LIMIT 50000")
    assert r.allowed
    assert _limit_value(r.rewritten_sql) == 1000
    assert any("clamp" in w.lower() for w in r.warnings)


def test_small_limit_kept_and_offset_preserved():
    r = check_sql("SELECT * FROM orders LIMIT 5 OFFSET 20")
    assert _limit_value(r.rewritten_sql) == 5
    assert "OFFSET 20" in r.rewritten_sql
    assert not any("LIMIT" in w for w in r.warnings)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM t LIMIT ALL",
        "SELECT * FROM t LIMIT NULL",
        "SELECT * FROM t LIMIT (SELECT 5000)",
        "SELECT * FROM t LIMIT 10%",
        "SELECT * FROM t LIMIT -1",
        "SELECT * FROM t LIMIT ?",
    ],
)
def test_non_literal_limit_replaced(sql):
    r = check_sql(sql)
    assert r.allowed, r.violations
    assert _limit_value(r.rewritten_sql) == 1000


def test_fetch_first_clamped():
    r = check_sql("SELECT * FROM t FETCH FIRST 5000 ROWS ONLY")
    assert r.allowed
    assert _limit_value(r.rewritten_sql) == 1000


def test_limit_applies_to_whole_union():
    r = check_sql("SELECT a FROM x UNION ALL SELECT a FROM y")
    tree = sqlglot.parse_one(r.rewritten_sql, read="duckdb")
    assert isinstance(tree, exp.Union)
    assert int(tree.args["limit"].expression.this) == 1000


def test_inner_limit_untouched():
    r = check_sql("SELECT * FROM (SELECT * FROM t LIMIT 99999) s")
    assert "99999" in r.rewritten_sql
    assert _limit_value(r.rewritten_sql) == 1000


def test_rewritten_sql_strips_comments_when_allowed():
    r = check_sql("SELECT 1 /* note */", GuardrailConfig(allow_comments=True))
    assert r.allowed
    assert "note" not in r.rewritten_sql


# ---------------------------- configurability ----------------------------
def test_custom_max_rows():
    r = check_sql("SELECT * FROM t LIMIT 500", GuardrailConfig(max_rows=100))
    assert _limit_value(r.rewritten_sql) == 100


def test_row_limit_can_be_disabled():
    r = check_sql("SELECT * FROM t", GuardrailConfig(max_rows=None))
    assert r.allowed
    assert _limit_value(r.rewritten_sql) is None


def test_custom_subquery_depth():
    sql = "SELECT * FROM (SELECT * FROM (SELECT 1) a) b"  # depth 2
    assert check_sql(sql).allowed
    assert not check_sql(sql, GuardrailConfig(max_subquery_depth=1)).allowed
    deep = "SELECT * FROM (SELECT * FROM (SELECT * FROM (SELECT * FROM (SELECT 1) a) b) c) d"
    assert check_sql(deep, GuardrailConfig(max_subquery_depth=None)).allowed


def test_comments_allowed_by_config():
    assert check_sql("SELECT 1 -- note", GuardrailConfig(allow_comments=True)).allowed
    # executable-comment tricks stay blocked even when comments are allowed
    smuggled = "SELECT 1 /*! ; DROP TABLE x */"
    assert not check_sql(smuggled, GuardrailConfig(allow_comments=True)).allowed
    # ... and comments never hide a second statement
    assert not check_sql(
        "SELECT 1; /* x */ DROP TABLE t", GuardrailConfig(allow_comments=True)
    ).allowed


def test_extra_blocked_function():
    cfg = GuardrailConfig(extra_blocked_functions=frozenset({"md5"}))
    assert check_sql("SELECT md5('x')").allowed
    r = check_sql("SELECT md5('x')", cfg)
    assert not r.allowed and "dangerous_function" in _rules(r)


def test_disabled_rule_is_skipped():
    sql = "SELECT * FROM (SELECT * FROM (SELECT * FROM (SELECT * FROM (SELECT 1) a) b) c) d"
    cfg = GuardrailConfig(disabled_rules=frozenset({"max_subquery_depth"}))
    assert check_sql(sql, cfg).allowed


def test_core_rules_cannot_be_disabled():
    cfg = GuardrailConfig(disabled_rules=frozenset({"multi_statement", "not_select", "no_ddl"}))
    assert not check_sql("SELECT 1; DROP TABLE x", cfg).allowed
    assert not check_sql("DROP TABLE x", cfg).allowed


def test_max_sql_length():
    r = check_sql("SELECT " + " + ".join(["1"] * 200), GuardrailConfig(max_sql_length=100))
    assert not r.allowed and "max_length" in _rules(r)


# ---------------------------- scan estimate (EXPLAIN stub) ----------------------------
def test_scan_estimate_stub_warns_when_not_wired():
    r = check_sql("SELECT * FROM t")
    assert r.allowed
    assert any("scan estimate" in w.lower() for w in r.warnings)


def test_scan_estimate_over_threshold_blocked():
    seen: list[str] = []

    def estimator(sql: str) -> int:
        seen.append(sql)
        return 5_000_000

    r = check_sql(
        "SELECT * FROM t", GuardrailConfig(max_scan_rows=1_000_000, scan_estimator=estimator)
    )
    assert not r.allowed and "scan_estimate" in _rules(r)
    assert seen and "LIMIT 1000" in seen[0], "estimator sees the rewritten SQL"


def test_scan_estimate_under_threshold_allowed():
    cfg = GuardrailConfig(max_scan_rows=1_000_000, scan_estimator=lambda s: 10)
    r = check_sql("SELECT * FROM t", cfg)
    assert r.allowed
    assert not any("scan estimate" in w.lower() for w in r.warnings)


def test_scan_estimator_error_fails_closed():
    def boom(sql: str) -> int:
        raise RuntimeError("db down")

    r = check_sql("SELECT * FROM t", GuardrailConfig(scan_estimator=boom))
    assert not r.allowed and "scan_estimate" in _rules(r)


def test_scan_estimator_not_called_for_blocked_sql():
    calls: list[str] = []
    check_sql("DROP TABLE t", GuardrailConfig(scan_estimator=lambda s: calls.append(s) or 0))
    assert calls == []


# ---------------------------- logging ----------------------------
def test_blocks_are_logged_with_reason(caplog):
    with caplog.at_level(logging.WARNING, logger="app.guardrails"):
        check_sql("SELECT 1; DROP TABLE x")
    assert any("multi_statement" in rec.getMessage() for rec in caplog.records)


def test_allowed_queries_not_logged_as_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="app.guardrails"):
        check_sql("SELECT * FROM orders LIMIT 5")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
