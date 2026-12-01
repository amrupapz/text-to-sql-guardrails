"""The M4b development sets (eval/dev.json, dev2.json, dev3.json, dev4.json): used for tuning the generator, so it must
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
DEV1 = json.loads((ROOT / "eval" / "dev.json").read_text())
DEV2 = json.loads((ROOT / "eval" / "dev2.json").read_text())
DEV3 = json.loads((ROOT / "eval" / "dev3.json").read_text())
DEV4 = json.loads((ROOT / "eval" / "dev4.json").read_text())
DEV = DEV1 + DEV2 + DEV3 + DEV4
GOLDEN = json.loads((ROOT / "eval" / "golden.json").read_text())


def _norm(q: str) -> str:
    return re.sub(r"\W+", " ", q.lower()).strip()


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    path = seed(tmp_path_factory.mktemp("dev") / "shop.duckdb")
    c = duckdb.connect(str(path), read_only=True)
    yield c
    c.close()


@pytest.mark.parametrize(("dev", "size"), [(DEV1, 20), (DEV2, 20), (DEV3, 20), (DEV4, 10)],
                         ids=["dev", "dev2", "dev3", "dev4"])
def test_valid_cases_each(dev, size):
    cases = [GoldenCase(**c) for c in dev]
    assert len(cases) == size


def test_ids_and_questions_unique_across_dev_sets():
    assert len({c["id"] for c in DEV}) == len(DEV)
    assert len({_norm(c["question"]) for c in DEV}) == len(DEV)


def test_all_cases_ok_with_sql():
    cases = [GoldenCase(**c) for c in DEV]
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


def test_dev3_yes_no_cases_cover_both_answers(con):
    answers = [con.execute(c["sql"]).fetchall() for c in DEV3 if "EXISTS" in c["sql"]]
    assert all(len(a) == 1 and isinstance(a[0][0], bool) for a in answers)
    assert {a[0][0] for a in answers} == {True, False}
