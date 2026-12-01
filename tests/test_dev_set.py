"""The M4b development set (eval/dev.json): used for tuning the generator, so it must
stay disjoint from the golden eval set, and its SQL must run."""
from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import pytest

from app import guardrails
from app.contracts import GoldenCase, QueryStatus
from scripts.seed_db import seed

ROOT = Path(__file__).resolve().parents[1]
DEV = json.loads((ROOT / "eval" / "dev.json").read_text())
GOLDEN = json.loads((ROOT / "eval" / "golden.json").read_text())


def _norm(q: str) -> str:
    return re.sub(r"\W+", " ", q.lower()).strip()


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    path = seed(tmp_path_factory.mktemp("dev") / "shop.duckdb")
    c = duckdb.connect(str(path), read_only=True)
    yield c
    c.close()


def test_twenty_valid_cases_with_unique_ids():
    cases = [GoldenCase(**c) for c in DEV]
    assert len(cases) == 20
    assert len({c.id for c in cases}) == 20
    assert all(c.expected_status == QueryStatus.OK and c.sql for c in cases)


def test_disjoint_from_golden():
    golden_q = {_norm(c["question"]) for c in GOLDEN}
    golden_ids = {c["id"] for c in GOLDEN}
    for c in DEV:
        assert _norm(c["question"]) not in golden_q, c["id"]
        assert c["id"] not in golden_ids


@pytest.mark.parametrize("case", DEV, ids=[c["id"] for c in DEV])
def test_sql_passes_guardrail_and_returns_rows(case, con):
    assert guardrails.check_sql(case["sql"]).allowed
    assert con.execute(case["sql"]).fetchall(), "dev SQL should return at least one row"
