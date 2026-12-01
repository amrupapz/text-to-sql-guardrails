"""M8: feedback loop. Thumbs-down -> eval/feedback_cases.json, thumbs-up -> few-shot.

Every test points the feedback files at tmp_path (env vars), and checks that
eval/golden.json is never written.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import feedback as fb
from app.api import HistoryStore, build_pipeline, create_app
from app.contracts import GoldenCase, QueryStatus
from app.feedback import FeedbackError, FeedbackStore, load_feedback_few_shots
from app.generator import Generator, LLMAnswer, select_few_shots
from app.llm import FakeLLM
from scripts.seed_db import seed

GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden.json"

Q = "Which payment-free channel had the fewest cancelled orders in 2023?"
SQL = ("SELECT channel, COUNT(*) AS cancelled FROM orders WHERE status = 'cancelled' "
       "AND order_date >= DATE '2023-01-01' AND order_date < DATE '2024-01-01' "
       "GROUP BY channel ORDER BY cancelled LIMIT 1")


def _digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def golden_untouched():
    before = _digest(GOLDEN)
    yield
    assert _digest(GOLDEN) == before, "golden.json must never be written by feedback"


@pytest.fixture
def paths(tmp_path, monkeypatch):
    cases, shots = tmp_path / "feedback_cases.json", tmp_path / "few_shot_feedback.json"
    monkeypatch.setenv("T2S_FEEDBACK_CASES", str(cases))
    monkeypatch.setenv("T2S_FEW_SHOT_FEEDBACK", str(shots))
    return cases, shots


@pytest.fixture
def store(paths):
    return FeedbackStore()


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("m8") / "shop.duckdb"
    seed(path)
    return path


@pytest.fixture(scope="module")
def schema(db_path):
    from app.api import load_schema
    return load_schema(db_path)


# ---------- thumbs-down ----------
def test_thumbs_down_appends_a_well_formed_case(store, paths):
    case, created = store.record_incorrect(Q, sql=SQL, status=QueryStatus.LOW_CONFIDENCE,
                                           comment="should count all channels",
                                           expected_sql="SELECT 1", confidence=0.42)
    assert created
    data = json.loads(paths[0].read_text())
    assert data == [case]
    parsed = GoldenCase.model_validate(data[0])          # same contract as golden cases
    assert parsed.question == Q and parsed.sql is None   # unverified: no golden SQL yet
    assert parsed.category == "feedback" and parsed.expected_status == QueryStatus.OK
    assert parsed.notes == "should count all channels"
    assert data[0]["generated_sql"] == SQL
    assert data[0]["generated_status"] == "low_confidence"
    assert data[0]["generated_confidence"] == 0.42
    assert data[0]["proposed_sql"] == "SELECT 1"
    assert data[0]["needs_review"] is True and data[0]["id"].startswith("fb_")


def test_thumbs_down_appends_and_dedupes(store, paths):
    store.record_incorrect(Q, sql=SQL)
    store.record_incorrect("How many orders shipped?", sql="SELECT COUNT(*) FROM orders")
    again, created = store.record_incorrect(f"  {Q.upper()} ", sql=SQL + ";")
    assert not created
    data = json.loads(paths[0].read_text())
    assert len(data) == 2 and again["id"] == data[0]["id"]
    assert len({c["id"] for c in data}) == 2


def test_thumbs_down_works_without_sql_for_clarifications(store, paths):
    case, _ = store.record_incorrect("Which customers are lapsed?",
                                     status=QueryStatus.CLARIFICATION,
                                     expected_status=QueryStatus.OK)
    assert case["generated_sql"] is None and case["generated_status"] == "clarification"
    GoldenCase.model_validate(case)


def test_thumbs_down_rejects_empty_question(store):
    with pytest.raises(FeedbackError):
        store.record_incorrect("   ")


def test_store_refuses_to_target_golden(tmp_path):
    with pytest.raises(FeedbackError):
        FeedbackStore(cases=GOLDEN, few_shots=tmp_path / "s.json")
    with pytest.raises(FeedbackError):
        FeedbackStore(cases=tmp_path / "c.json", few_shots=tmp_path / "golden.json")


def test_default_paths_are_the_feedback_files(monkeypatch):
    monkeypatch.delenv("T2S_FEEDBACK_CASES", raising=False)
    monkeypatch.delenv("T2S_FEW_SHOT_FEEDBACK", raising=False)
    s = FeedbackStore()
    assert s.cases_path.name == "feedback_cases.json"
    assert s.few_shots_path.name == "few_shot_feedback.json"
    assert s.cases_path.parent.name == s.few_shots_path.parent.name == "eval"


# ---------- thumbs-up ----------
def test_thumbs_up_adds_a_few_shot(store, paths):
    ex, created = store.record_correct(Q, "```sql\n" + SQL + ";\n```", explanation="ok")
    assert created
    data = json.loads(paths[1].read_text())
    assert data == [ex]
    assert ex["sql"] == SQL and ex["tables"] == ["orders"] and ex["kind"] == "sql"


def test_thumbs_up_tables_skip_ctes(store):
    ex, _ = store.record_correct(
        "Top customers by completed spend",
        "WITH spend AS (SELECT customer_id, SUM(total_amount) AS s FROM orders "
        "WHERE status = 'completed' GROUP BY customer_id) SELECT c.first_name, sp.s "
        "FROM spend sp JOIN customers c ON c.customer_id = sp.customer_id "
        "ORDER BY sp.s DESC LIMIT 5")
    assert sorted(ex["tables"]) == ["customers", "orders"]


def test_thumbs_up_dedupes_and_newer_sql_replaces(store, paths):
    first, _ = store.record_correct(Q, SQL)
    _, created = store.record_correct(Q.lower(), SQL)
    assert not created
    newer = SQL.replace("LIMIT 1", "LIMIT 2")
    replaced, created = store.record_correct(Q, newer)
    assert created and replaced["id"] == first["id"]
    data = json.loads(paths[1].read_text())
    assert len(data) == 1 and data[0]["sql"] == newer


@pytest.mark.parametrize("bad", [
    "DELETE FROM orders",
    "SELECT 1; SELECT 2",
    "SELECT * FROM read_csv('/etc/passwd')",
    "not sql at all",
    "",
])
def test_thumbs_up_rejects_unsafe_or_invalid_sql(store, paths, bad):
    with pytest.raises(FeedbackError):
        store.record_correct("some question", bad)
    assert not paths[1].exists()


def test_thumbs_up_refuses_golden_question_or_sql(store, paths):
    golden = next(c for c in json.loads(GOLDEN.read_text()) if c.get("sql"))
    with pytest.raises(FeedbackError, match="golden"):
        store.record_correct(golden["question"], SQL)
    with pytest.raises(FeedbackError, match="golden"):
        store.record_correct("a brand new question", golden["sql"])
    assert not paths[1].exists()


# ---------- generator picks it up ----------
def test_loader_reads_and_reloads_on_change(store, paths):
    assert load_feedback_few_shots() == ()
    store.record_correct(Q, SQL)
    shots = load_feedback_few_shots()
    assert [s.question for s in shots] == [Q] and shots[0].tables == ("orders",)
    store.record_correct("Average order value per channel",
                         "SELECT channel, AVG(total_amount) FROM orders GROUP BY channel")
    assert len(load_feedback_few_shots()) == 2


def test_loader_survives_bad_files(paths):
    paths[1].write_text("{not json")
    assert load_feedback_few_shots() == ()
    paths[1].write_text(json.dumps([{"question": "q"}, {"question": "ok", "sql":
                                    "SELECT COUNT(*) FROM orders", "tables": ["orders"]}]))
    os.utime(paths[1], ns=(1, 1))   # force a fresh stamp regardless of clock resolution
    assert [s.question for s in load_feedback_few_shots()] == ["ok"]


def test_generator_prompt_includes_thumbs_up_example(store, schema):
    gen = Generator(FakeLLM(), schema)
    system, _ = gen.prompt(Q)
    assert Q not in system
    store.record_correct(Q, SQL)
    system, _ = gen.prompt(Q)
    assert f"Question: {Q}" in system and SQL in system
    shots = select_few_shots(Q, schema, (*gen.few_shots, *load_feedback_few_shots()))
    assert shots[0].question == Q                       # ranked first for its own question
    off, _ = Generator(FakeLLM(), schema, use_feedback=False).prompt(Q)
    assert Q not in off


# ---------- API ----------
@pytest.fixture
def client(db_path, paths):
    fake = FakeLLM()
    pipeline = build_pipeline(fake, db_path)
    app = create_app(pipeline, history=HistoryStore())
    with TestClient(app, raise_server_exceptions=False) as c:
        c.fake = fake
        yield c
    pipeline.close()


def test_api_thumbs_down_and_up(client, paths):
    r = client.post("/v1/feedback", json={"verdict": "incorrect", "question": Q, "sql": SQL,
                                          "status": "ok", "confidence": 0.9})
    assert r.status_code == 200, r.text
    assert r.json()["recorded"] == "eval_case" and r.json()["created"]
    GoldenCase.model_validate(json.loads(paths[0].read_text())[0])

    r = client.post("/v1/feedback", json={"verdict": "correct", "question": Q, "sql": SQL})
    assert r.status_code == 200 and r.json()["recorded"] == "few_shot"
    assert json.loads(paths[1].read_text())[0]["question"] == Q

    # the next generation picks the example up
    client.fake.queue_model(LLMAnswer(kind="sql", sql=SQL, explanation="x"))
    client.post("/v1/query", json={"question": Q})
    assert f"Question: {Q}" in client.fake.calls[0]["system"]


def test_api_feedback_rejects_bad_input(client, paths):
    r = client.post("/v1/feedback", json={"verdict": "correct", "question": Q})
    assert r.status_code == 422
    r = client.post("/v1/feedback", json={"verdict": "correct", "question": Q,
                                          "sql": "DROP TABLE orders"})
    assert r.status_code == 422 and "Traceback" not in r.text
    r = client.post("/v1/feedback", json={"verdict": "meh", "question": Q})
    assert r.status_code == 422
    assert not paths[0].exists() and not paths[1].exists()


def test_api_run_edited_sql_goes_through_guardrail(client):
    r = client.post("/v1/run", json={"sql": "DELETE FROM orders", "question": "q",
                                     "session_id": "s1"})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "blocked"
    assert body["result"] is None and body["guardrail"]["allowed"] is False

    r = client.post("/v1/run", json={"sql": "SELECT COUNT(*) AS n FROM orders",
                                     "question": "how many orders", "session_id": "s1"})
    body = r.json()
    assert body["status"] in ("ok", "low_confidence"), body
    assert body["result"]["rows"][0][0] > 0
    assert body["confidence"] is not None or body["reasons"]

    r = client.post("/v1/run", json={"sql": "SELECT nope FROM orders", "session_id": "s1"})
    assert r.json()["status"] == "error" and "Binder" not in r.text

    hist = client.get("/v1/history", params={"session_id": "s1"}).json()["entries"]
    assert [e["status"] for e in hist] == ["error", body["status"], "blocked"]



def test_feedback_module_never_targets_golden():
    assert fb.GOLDEN_PATH.name == "golden.json"
    assert fb.GOLDEN_PATH not in (fb.DEFAULT_CASES_PATH, fb.DEFAULT_FEW_SHOTS_PATH)
