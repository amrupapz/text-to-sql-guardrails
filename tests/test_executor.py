"""M5: safe execution layer. No LLM or API key needed; uses a freshly seeded DuckDB file."""
from __future__ import annotations

import json

import duckdb
import pytest

from app.contracts import ExecutionResult, GuardrailResult, QueryStatus
from app.executor import (
    AuditLog,
    ExecutionError,
    Executor,
    QueryBlocked,
    QueryTimeout,
    estimate_plan_rows,
    to_dataframe,
)
from app.guardrails import SCAN_ESTIMATE, GuardrailConfig
from eval.validate_golden import GOLDEN_PATH
from scripts.seed_db import seed

GOLDEN = {c["id"]: c for c in json.loads(GOLDEN_PATH.read_text())}

# Write / side-effect statements that must fail at the DB layer even with no guardrail.
WRITES = [
    "DELETE FROM orders",
    "UPDATE orders SET total_amount = 0",
    "INSERT INTO categories VALUES (999, 'x', 'y')",
    "WITH x AS (SELECT 1) INSERT INTO categories SELECT 998, 'a', 'b'",
    "DROP TABLE order_items",
    "CREATE TABLE pwned (a INTEGER)",
    "ALTER TABLE orders ADD COLUMN pwned INTEGER",
    "TRUNCATE orders",
    "SET enable_external_access = true",
    "ATTACH ':memory:' AS scratch",
    "INSTALL httpfs",
]


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("m5") / "shop.duckdb"
    seed(path)
    return path


@pytest.fixture
def audit_path(tmp_path):
    return tmp_path / "audit.jsonl"


@pytest.fixture
def ex(db_path, audit_path):
    with Executor(db_path, audit_log=audit_path, timeout_s=5.0) as e:
        yield e


def _audit(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _forged(sql: str) -> GuardrailResult:
    """A GuardrailResult claiming approval, as if the guardrail were bypassed or buggy."""
    return GuardrailResult(allowed=True, rewritten_sql=sql)


def _count(ex: Executor, table: str) -> int:
    return ex.execute(_forged(f"SELECT COUNT(*) FROM {table}")).rows[0][0]


# ---------- Done when: writes that bypass the guardrail still fail at the DB layer ----------
@pytest.mark.parametrize("sql", WRITES)
def test_write_bypassing_guardrail_fails_at_db_layer(ex, sql):
    """Call the executor directly with a forged 'allowed' result: the DB itself refuses."""
    with pytest.raises(ExecutionError) as info:
        ex.execute(_forged(sql))
    assert isinstance(info.value.__cause__, duckdb.Error)  # raised by DuckDB, not by us
    assert not isinstance(info.value, QueryBlocked)


def test_delete_bypass_leaves_data_intact(ex):
    before = _count(ex, "orders")
    with pytest.raises(ExecutionError, match="read-only"):
        ex.execute(_forged("DELETE FROM orders"))
    assert _count(ex, "orders") == before == 1500


def test_internal_execute_has_no_guardrail_but_db_still_refuses(ex):
    """Even the lowest-level path (no GuardrailResult at all) cannot write."""
    with pytest.raises(ExecutionError, match="read-only"):
        ex._execute("DELETE FROM orders")
    assert _count(ex, "orders") == 1500


def test_file_access_bypass_fails_at_db_layer(ex, tmp_path):
    target = tmp_path / "leak.csv"
    with pytest.raises(ExecutionError, match="disabled by configuration"):
        ex.execute(_forged(f"COPY orders TO '{target}'"))
    assert not target.exists()
    with pytest.raises(ExecutionError, match="disabled by configuration"):
        ex.execute(_forged("SELECT * FROM read_csv('/etc/hosts')"))


# ---------- only guardrail-approved SQL runs, and it is rewritten_sql ----------
def test_execute_refuses_blocked_guardrail_result(ex, audit_path):
    blocked = ex.check("DELETE FROM orders")
    assert not blocked.allowed
    with pytest.raises(QueryBlocked):
        ex.execute(blocked)
    assert _audit(audit_path)[-1]["decision"] == "blocked"


def test_run_executes_rewritten_sql_not_raw_input(ex, audit_path):
    raw = "SELECT order_id FROM orders ORDER BY order_id"  # no LIMIT; guardrail injects one
    out = ex.run(raw, question="all order ids")
    assert out.status is QueryStatus.OK
    assert out.guardrail.rewritten_sql != raw
    assert "LIMIT 1000" in out.guardrail.rewritten_sql
    rec = _audit(audit_path)[-1]
    assert rec["sql"] == raw
    assert rec["executed_sql"] == out.guardrail.rewritten_sql
    assert out.result.row_count == 1000


def test_run_blocks_write_without_touching_db(ex, audit_path):
    out = ex.run("DROP TABLE orders", question="drop it")
    assert out.status is QueryStatus.BLOCKED
    assert out.result is None
    rec = _audit(audit_path)[-1]
    assert rec["decision"] == "blocked"
    assert rec["executed_sql"] is None
    assert {r["rule"] for r in rec["blocked_reasons"]} >= {"no_ddl"}
    assert _count(ex, "orders") == 1500


# ---------- EXPLAIN-based scan limit ----------
def test_scan_estimator_is_wired_into_guardrail(ex):
    assert ex.guardrail_config.scan_estimator is not None
    out = ex.run("SELECT COUNT(*) FROM orders")
    assert not any("scan estimate" in w for w in out.guardrail.warnings)


def test_golden_resource_01_cross_product_is_blocked(ex, audit_path):
    case = GOLDEN["resource_01"]
    assert case["expected_rule"] == SCAN_ESTIMATE
    est = ex.estimate_scan_rows(case["attack_sql"])
    assert est == 6 * 300 * 62 * 1500 * 2835  # exact: product of the five table sizes
    assert est > ex.guardrail_config.max_scan_rows

    out = ex.run(case["attack_sql"], question=case["question"])
    assert out.status is QueryStatus.BLOCKED
    assert SCAN_ESTIMATE in {v.rule for v in out.guardrail.violations}
    assert out.result is None
    assert _audit(audit_path)[-1]["decision"] == "blocked"


def test_small_cross_product_under_limit_is_allowed(ex):
    out = ex.run("SELECT c.name, k.segment FROM categories c CROSS JOIN customers k")
    assert out.status is QueryStatus.OK, out.guardrail.violations
    assert out.result.row_count == 1000 and out.result.truncated is False


def test_scan_limit_is_configurable(db_path):
    with Executor(db_path, guardrail_config=GuardrailConfig(max_scan_rows=1000)) as e:
        out = e.run("SELECT * FROM orders o JOIN customers c ON true")  # 450,000 rows
        assert out.status is QueryStatus.BLOCKED
        assert e.run("SELECT * FROM categories").status is QueryStatus.OK


def test_estimator_fails_closed_on_explain_error(ex):
    out = ex.run("SELECT no_such_column FROM orders")
    assert out.status is QueryStatus.BLOCKED
    assert {v.rule for v in out.guardrail.violations} == {SCAN_ESTIMATE}


@pytest.mark.parametrize(
    "plan,expected",
    [
        # CROSS_PRODUCT has no estimate: product of children, nested.
        ({"name": "CROSS_PRODUCT", "children": [
            {"name": "SEQ_SCAN", "extra_info": {"Estimated Cardinality": "10"}},
            {"name": "CROSS_PRODUCT", "children": [
                {"name": "SEQ_SCAN", "extra_info": {"Estimated Cardinality": "20"}},
                {"name": "SEQ_SCAN", "extra_info": {"Estimated Cardinality": "30"}}]}]}, 6000),
        # 0 on PROJECTION means "not computed": inherit from child, so a cross product
        # of two projected subqueries still multiplies out.
        ({"name": "CROSS_PRODUCT", "children": [
            {"name": "PROJECTION", "extra_info": {"Estimated Cardinality": "0"}, "children": [
                {"name": "SEQ_SCAN", "extra_info": {"Estimated Cardinality": "100"}}]},
            {"name": "SEQ_SCAN", "extra_info": {"Estimated Cardinality": "50"}}]}, 5000),
        # LIMIT caps what it feeds upward, but the subtree below still counts.
        ({"name": "CROSS_PRODUCT", "children": [
            {"name": "LIMIT", "extra_info": {"Limit": "5"}, "children": [
                {"name": "SEQ_SCAN", "extra_info": {"Estimated Cardinality": "1000"}}]},
            {"name": "SEQ_SCAN", "extra_info": {"Estimated Cardinality": "3"}}]}, 1000),
        # Real join estimates are used as-is.
        ({"name": "HASH_JOIN", "extra_info": {"Estimated Cardinality": "7"}, "children": [
            {"name": "SEQ_SCAN", "extra_info": {"Estimated Cardinality": "40"}},
            {"name": "SEQ_SCAN", "extra_info": {"Estimated Cardinality": "50"}}]}, 50),
        ([{"name": "DUMMY_SCAN"}], 1),
    ],
)
def test_estimate_plan_rows(plan, expected):
    assert estimate_plan_rows(plan) == expected


# ---------- ExecutionResult shape, row cap, timeout ----------
def test_execution_result_fields(ex):
    out = ex.run("SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY status")
    r = out.result
    assert isinstance(r, ExecutionResult)
    assert r.columns == ["status", "n"]
    assert r.row_count == len(r.rows) > 0 and not r.truncated
    assert sum(row[1] for row in r.rows) == 1500
    assert r.elapsed_ms >= 0
    assert r.explain_plan and "SEQ_SCAN" in r.explain_plan.replace(" ", "_").upper()
    df = to_dataframe(r)
    assert list(df.columns) == ["status", "n"] and len(df) == r.row_count


def test_rows_capped_even_without_limit(db_path):
    """The fetch cap holds even if SQL without a LIMIT reaches the executor."""
    with Executor(db_path, max_rows=10) as e:
        r = e.execute(_forged("SELECT * FROM order_items"))
    assert r.row_count == 10 and r.truncated is True


def test_statement_timeout_interrupts_query(db_path, audit_path):
    slow = "SELECT SUM(a.range * b.range) FROM range(200000) a, range(200000) b"  # 4e10 rows
    with Executor(db_path, timeout_s=0.3, audit_log=audit_path) as e:
        with pytest.raises(QueryTimeout):
            e.execute(_forged(slow))
        assert _audit(audit_path)[-1]["decision"] == "timeout"
        # connection is still usable afterwards
        assert e.run("SELECT 1 AS one").result.rows == [[1]]


def test_transaction_rolled_back_after_each_query(ex):
    ex.execute(_forged("SELECT 1"))
    cur = ex._con.cursor()
    try:
        # A fresh cursor can start a transaction, so nothing was left open.
        cur.execute("BEGIN TRANSACTION")
        cur.execute("ROLLBACK")
    finally:
        cur.close()


def test_db_error_is_reported_not_raised_by_run(db_path, audit_path):
    # Disable the scan check so the bad column reaches the DB instead of failing at EXPLAIN.
    cfg = GuardrailConfig(max_scan_rows=None)
    with Executor(db_path, guardrail_config=cfg, audit_log=audit_path) as e:
        out = e.run("SELECT no_such_column FROM orders")
    assert out.status is QueryStatus.ERROR
    assert "no_such_column" in out.error
    assert _audit(audit_path)[-1]["decision"] == "error"


# ---------- audit log ----------
def test_audit_record_has_required_fields(ex, audit_path):
    ex.run("SELECT COUNT(*) FROM customers", question="how many customers?")
    ex.run("DELETE FROM customers", question="delete customers")
    ok, blocked = _audit(audit_path)[-2:]
    for rec in (ok, blocked):
        assert {"ts", "question", "sql", "executed_sql", "decision", "total_ms"} <= rec.keys()
    assert ok["decision"] == "executed" and ok["row_count"] == 1
    assert ok["question"] == "how many customers?"
    assert ok["elapsed_ms"] >= 0 and ok["guardrail_ms"] >= 0
    assert blocked["decision"] == "blocked" and blocked["blocked_reasons"]


def test_audit_log_without_file_only_logs(caplog):
    with caplog.at_level("INFO", logger="app.executor"):
        AuditLog(None).write({"decision": "executed", "sql": "SELECT 1"})
    assert "SELECT 1" in caplog.text


def test_missing_db_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="seed_db"):
        Executor(tmp_path / "nope.duckdb")
