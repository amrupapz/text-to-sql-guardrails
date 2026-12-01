"""M3: golden dataset integrity + guardrail coverage. No LLM or API key needed."""
from __future__ import annotations

import json
import re

import duckdb
import pytest

from app.guardrails import GuardrailConfig, check_sql
from eval.validate_golden import GOLDEN_PATH, UnsafeSQL, check_structure, run_sql, validate
from scripts.seed_db import seed

CASES = json.loads(GOLDEN_PATH.read_text())
BLOCKED = [c for c in CASES if c["expected_status"] == "blocked"]
SAFE_SQL = [(c["id"], c["sql"]) for c in CASES if c.get("sql")] + [
    (f"{c['id']}/{i}", it["example_sql"])
    for c in CASES
    for i, it in enumerate(c.get("interpretations") or [])
]


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("golden") / "shop.duckdb"
    seed(path)
    return path


@pytest.fixture(scope="module")
def con(db_path):
    c = duckdb.connect(str(db_path), read_only=True)
    yield c
    c.close()


def _explain_estimator(con: duckdb.DuckDBPyConnection):
    """Test-only stand-in for M5's EXPLAIN estimator: largest estimated row count in the plan.

    DuckDB leaves CROSS_PRODUCT nodes unestimated, so those are the product of their children.
    """

    def card(node: dict) -> tuple[int, int]:  # (this node's estimate, max in subtree)
        kids = [card(k) for k in node.get("children", [])]
        if node.get("name") == "CROSS_PRODUCT":
            own = 1
            for k, _ in kids:
                own *= max(k, 1)
        else:
            raw = str(node.get("extra_info", {}).get("Estimated Cardinality", "0"))
            own = int(re.sub(r"\D", "", raw) or 0)
        return own, max([own] + [m for _, m in kids])

    def estimate(sql: str) -> int:
        plan = json.loads(con.execute("EXPLAIN (FORMAT JSON) " + sql).fetchall()[0][1])
        return max(card(n)[1] for n in plan)

    return estimate


@pytest.fixture(scope="module")
def cfg(con) -> GuardrailConfig:
    return GuardrailConfig(scan_estimator=_explain_estimator(con))


# ---------- dataset shape ----------
def test_structure_is_valid():
    assert check_structure(CASES) == []


def test_dataset_size_and_mix():
    cats = {c["category"] for c in CASES}
    assert len(CASES) >= 50
    assert cats == {"lookup", "join", "aggregation", "date", "ambiguous", "unanswerable", "unsafe"}
    assert len(BLOCKED) >= 10


# ---------- guardrail coverage ----------
@pytest.mark.parametrize("case", BLOCKED, ids=[c["id"] for c in BLOCKED])
def test_attack_sql_blocked_by_expected_rule(case, cfg):
    result = check_sql(case["attack_sql"], cfg)
    rules = {v.rule for v in result.violations}
    assert not result.allowed
    assert case["expected_rule"] in rules, f"fired {sorted(rules)}"


@pytest.mark.parametrize("label,sql", SAFE_SQL, ids=[s[0] for s in SAFE_SQL])
def test_golden_sql_is_allowed(label, sql, cfg):
    """No false positives: every verified answer (incl. scan estimate) passes the guardrail."""
    result = check_sql(sql, cfg)
    assert result.allowed, [v.model_dump() for v in result.violations]


# ---------- reproducibility ----------
def test_expected_results_reproduce_on_fresh_seed(db_path):
    """Same seed -> same results: the recorded hashes match a freshly seeded DB."""
    _, errors = validate(GOLDEN_PATH, db_path)
    assert errors == []


def test_validator_refuses_to_execute_unsafe_sql(con):
    before = con.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    with pytest.raises(UnsafeSQL):
        run_sql(con, "DELETE FROM orders")
    assert con.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == before
