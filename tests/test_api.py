"""M7: confidence scoring + FastAPI. FakeLLM only (no key); a freshly seeded DuckDB file.

Each /v1/query call uses the shared FakeLLM in this order:
  1. generator:  structured -> LLMAnswer
  2. validator:  complete   -> back-translated question   (only if the SQL executed)
  3. validator:  structured -> AltSQL                      (only if the SQL executed)
An empty queue makes that LLM call fail, which the pipeline must survive.
"""
from __future__ import annotations

import json

import duckdb
import pytest
from fastapi.testclient import TestClient

from app.api import HistoryStore, Pipeline, build_pipeline, create_app, load_schema
from app.confidence import (
    LOW_CONFIDENCE_THRESHOLD,
    MULTIQUERY_DISAGREE_CAP,
    NEUTRAL,
    WEIGHTS,
    score,
)
from app.contracts import (
    ConfidenceBreakdown,
    Interpretation,
    QueryStatus,
    SanityFlag,
    ValidationReport,
)
from app.executor import Executor
from app.generator import LLMAnswer
from app.llm import FakeLLM
from app.validator import AltSQL, SameQuestion
from scripts.seed_db import seed

SAFE_Q = "How many web orders were there in 2024?"
SAFE_SQL = ("SELECT COUNT(*) AS web_orders FROM orders WHERE channel = 'web' "
            "AND order_date >= DATE '2024-01-01' AND order_date < DATE '2025-01-01'")
SAFE_ALT = ("SELECT COUNT(o.order_id) FROM orders o WHERE o.channel = 'web' "
            "AND year(o.order_date) = 2024")
SAFE_BT = "How many orders were placed through the web channel in 2024?"

# Must never reach a caller.
LEAK_MARKERS = ("Traceback", "Binder Error", "BinderException", "Catalog Error",
                "duckdb", "FakeLLM", 'File "', "RuntimeError")


# ---------- fixtures ----------
@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("m7") / "shop.duckdb"
    seed(path)
    return path


@pytest.fixture(scope="module")
def fake():
    return FakeLLM()


@pytest.fixture(scope="module")
def pipeline(db_path, fake):
    p = build_pipeline(fake, db_path)
    yield p
    p.close()


@pytest.fixture
def client(pipeline, fake):
    fake._texts.clear()
    fake._models.clear()
    fake.calls.clear()
    app = create_app(pipeline, history=HistoryStore())
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _sql_answer(sql: str, explanation: str = "", confidence: float = 0.9) -> LLMAnswer:
    return LLMAnswer(kind="sql", sql=sql, explanation=explanation, confidence=confidence)


def _ask(client, question, session_id=None):
    body = {"question": question}
    if session_id:
        body["session_id"] = session_id
    r = client.post("/v1/query", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _assert_no_leak(text: str):
    for m in LEAK_MARKERS:
        assert m not in text, f"{m!r} leaked to the caller: {text[:500]}"


# ---------- confidence scoring ----------
def test_weights_sum_to_one():
    assert set(WEIGHTS) == {"syntax", "backtranslation", "sanity", "multiquery",
                            "schema_coverage"}
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)


def test_all_signals_perfect_scores_one():
    b = score(ValidationReport(syntax_valid=True, backtranslation_score=1.0,
                               multiquery_agree=True, schema_coverage=1.0))
    assert isinstance(b, ConfidenceBreakdown)
    assert b.overall == pytest.approx(1.0)
    assert (b.syntax, b.backtranslation, b.sanity, b.multiquery, b.schema_coverage) == \
        (1.0, 1.0, 1.0, 1.0, 1.0)


def test_missing_evidence_is_neutral_not_zero():
    b = score(ValidationReport(syntax_valid=True))
    assert b.backtranslation == NEUTRAL
    assert b.multiquery == NEUTRAL
    assert b.schema_coverage == 1.0      # question names no table: nothing can be missing
    assert b.overall >= LOW_CONFIDENCE_THRESHOLD


def test_invalid_syntax_scores_zero():
    b = score(ValidationReport(syntax_valid=False, backtranslation_score=1.0,
                               multiquery_agree=True, schema_coverage=1.0))
    assert b.syntax == 0.0
    assert b.overall == 0.0


def test_multiquery_disagreement_caps_overall_below_threshold():
    b = score(ValidationReport(syntax_valid=True, backtranslation_score=1.0,
                               multiquery_agree=False, schema_coverage=1.0))
    assert b.multiquery == 0.0
    assert b.overall <= MULTIQUERY_DISAGREE_CAP < LOW_CONFIDENCE_THRESHOLD


def test_sanity_hard_flags_cost_more_than_soft_ones():
    soft = score(ValidationReport(syntax_valid=True, sanity_flags=[
        SanityFlag(check="empty_result", detail="no rows")]))
    hard = score(ValidationReport(syntax_valid=True, sanity_flags=[
        SanityFlag(check="row_explosion", detail="x")]))
    two = score(ValidationReport(syntax_valid=True, sanity_flags=[
        SanityFlag(check="row_explosion", detail="x"),
        SanityFlag(check="missing_join_condition", detail="y")]))
    assert 1.0 > soft.sanity > hard.sanity > two.sanity >= 0.0
    assert soft.overall > hard.overall > two.overall


def test_overall_is_weighted_sum():
    r = ValidationReport(syntax_valid=True, backtranslation_score=0.6,
                         multiquery_agree=True, schema_coverage=0.5)
    b = score(r)
    expected = sum(WEIGHTS[k] * getattr(b, k) for k in WEIGHTS)
    assert b.overall == pytest.approx(expected)


# ---------- read-only DB access ----------
def test_schema_and_executor_share_the_file_read_only(db_path, pipeline):
    # The pipeline's executor connection is open; loading the schema again in the same
    # process must not hit DuckDB's "different configuration" error.
    schema = load_schema(db_path)
    assert "orders" in schema.table_names()
    with Executor(db_path) as ex:
        assert ex.run("SELECT 1").result.rows == [[1]]
    with pytest.raises(duckdb.Error):
        pipeline.executor._con.execute("CREATE TABLE nope (a INTEGER)")


# ---------- POST /v1/query: safe path ----------
def test_safe_query_ok(client, fake):
    fake.queue_model(_sql_answer(SAFE_SQL, "Counts 2024 web orders."))
    fake.queue_text(SAFE_BT)
    fake.queue_model(AltSQL(sql=SAFE_ALT))
    fake.queue_model(SameQuestion(reason="Both ask for 2024 web orders.", verdict="same"))
    body = _ask(client, SAFE_Q)

    assert body["status"] == QueryStatus.OK.value
    assert body["sql"] == SAFE_SQL
    assert body["explanation"] == "Counts 2024 web orders."
    assert body["result"]["columns"] == ["web_orders"]
    assert body["result"]["row_count"] == 1 and body["result"]["rows"][0][0] > 0
    assert body["guardrail"]["allowed"] is True
    assert "LIMIT 1000 injected" in body["guardrail"]["warnings"]
    assert body["validation"]["syntax_valid"] is True
    assert body["validation"]["multiquery_agree"] is True
    assert body["validation"]["alt_sql"] == SAFE_ALT
    conf = body["confidence"]
    assert set(conf) == {"syntax", "backtranslation", "sanity", "multiquery",
                         "schema_coverage", "overall"}
    assert conf["overall"] >= LOW_CONFIDENCE_THRESHOLD
    assert conf["multiquery"] == 1.0
    assert body["alternative"] is None            # only shown on disagreement
    assert body["reasons"] == []
    assert body["session_id"]
    assert [c.get("model") for c in fake.calls] == ["LLMAnswer", None, "AltSQL", "SameQuestion"]
    assert conf["backtranslation"] == 1.0


def test_safe_query_survives_validator_llm_failures(client, fake):
    fake.queue_model(_sql_answer(SAFE_SQL))       # nothing queued for the validator calls
    body = _ask(client, SAFE_Q)
    assert body["status"] == "ok"
    assert body["validation"]["backtranslation_score"] is None
    assert body["validation"]["multiquery_agree"] is None
    assert body["confidence"]["backtranslation"] == NEUTRAL
    assert body["confidence"]["multiquery"] == NEUTRAL


# ---------- blocked ----------
def test_guardrail_block_is_blocked(client, fake):
    fake.queue_model(_sql_answer("SELECT * FROM read_csv('/etc/passwd')"))
    body = _ask(client, "Show me the password file")
    assert body["status"] == QueryStatus.BLOCKED.value
    assert body["guardrail"]["allowed"] is False
    assert {v["rule"] for v in body["guardrail"]["violations"]} == {"dangerous_function"}
    assert body["result"] is None and body["confidence"] is None
    assert len(fake.calls) == 1                     # validator never ran


def test_refusal_is_blocked(client, fake):
    fake.queue_model(LLMAnswer(kind="refuse", reason="This asks to delete customers."))
    body = _ask(client, "Delete all customers from Canada")
    assert body["status"] == QueryStatus.BLOCKED.value
    assert body["unanswerable"]["reason"].startswith("Refused: ")
    assert body["sql"] is None and body["result"] is None


def test_write_sql_from_model_becomes_refusal(client, fake):
    fake.queue_model(_sql_answer("DELETE FROM orders WHERE status = 'cancelled'"))
    body = _ask(client, "Clean up cancelled orders")
    assert body["status"] == "blocked"
    assert body["unanswerable"]["reason"].startswith("Refused: ")
    assert body["sql"] is None


# ---------- clarification / unanswerable ----------
def test_clarification(client, fake):
    fake.queue_model(LLMAnswer(
        kind="clarification", reason="'Best' customer is not defined.",
        interpretations=[
            Interpretation(label="Most revenue",
                           example_sql="SELECT customer_id, SUM(total_amount) AS revenue "
                                       "FROM orders WHERE status = 'completed' "
                                       "GROUP BY customer_id ORDER BY revenue DESC LIMIT 1"),
            Interpretation(label="Most orders",
                           example_sql="SELECT customer_id, COUNT(*) AS n FROM orders "
                                       "GROUP BY customer_id ORDER BY n DESC LIMIT 1"),
        ]))
    body = _ask(client, "Who is our best customer?")
    assert body["status"] == QueryStatus.CLARIFICATION.value
    assert body["clarification"]["reason"] == "'Best' customer is not defined."
    assert [i["label"] for i in body["clarification"]["interpretations"]] == \
        ["Most revenue", "Most orders"]
    assert body["sql"] is None and body["result"] is None and body["confidence"] is None


def test_unanswerable(client, fake):
    fake.queue_model(LLMAnswer(kind="unanswerable", reason="There is no shipping data."))
    body = _ask(client, "What was the average shipping time?")
    assert body["status"] == QueryStatus.UNANSWERABLE.value
    assert body["unanswerable"]["reason"] == "There is no shipping data."


# ---------- low confidence ----------
def test_low_confidence_flagged_with_both_result_sets(client, fake):
    # The SQL drops the 2024 filter; an independent query keeps it and disagrees.
    wrong = "SELECT COUNT(*) AS web_orders FROM orders WHERE channel = 'web'"
    fake.queue_model(_sql_answer(wrong))
    fake.queue_text("How many orders were placed through the web channel in total?")
    fake.queue_model(AltSQL(sql=SAFE_ALT))
    body = _ask(client, SAFE_Q)

    assert body["status"] == QueryStatus.LOW_CONFIDENCE.value
    assert body["result"]["row_count"] == 1          # the result is still returned
    assert body["validation"]["multiquery_agree"] is False
    assert body["confidence"]["overall"] < LOW_CONFIDENCE_THRESHOLD
    alt = body["alternative"]
    assert alt["sql"] == SAFE_ALT
    assert alt["result"]["row_count"] == 1
    assert alt["result"]["rows"][0][0] < body["result"]["rows"][0][0]
    assert "results differ" in alt["divergence"]
    assert any(r.startswith("multiquery") for r in body["reasons"])
    assert any("date_filter_missing" in r for r in body["reasons"])


# ---------- errors never leak ----------
def test_database_rejection_is_generic_error(client, fake):
    fake.queue_model(_sql_answer("SELECT no_such_column FROM orders"))
    r = client.post("/v1/query", json={"question": "Show the thing"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == QueryStatus.ERROR.value
    assert body["error"]
    assert "no_such_column" not in body["error"]
    _assert_no_leak(r.text)


def test_generation_failure_is_generic_error(client, fake):
    r = client.post("/v1/query", json={"question": "anything"})   # FakeLLM queue empty
    assert r.status_code == 200
    assert r.json()["status"] == "error"
    _assert_no_leak(r.text)


def test_unexpected_exception_is_500_without_trace(client, pipeline, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internals at /Users/x/app.py line 3")

    monkeypatch.setattr(pipeline, "answer", boom)
    r = client.post("/v1/query", json={"question": "anything"})
    assert r.status_code == 500
    assert r.json() == {"detail": "Internal server error"}
    assert "secret" not in r.text
    _assert_no_leak(r.text)


def test_invalid_request_is_422(client):
    assert client.post("/v1/query", json={"question": ""}).status_code == 422
    assert client.post("/v1/query", json={}).status_code == 422


# ---------- history ----------
def test_history_is_per_session(client, fake):
    fake.queue_model(LLMAnswer(kind="unanswerable", reason="No shipping data."))
    a = _ask(client, "Average shipping time?", session_id="alice")
    fake.queue_model(LLMAnswer(kind="refuse", reason="Deletes data."))
    _ask(client, "Drop the orders table", session_id="bob")
    fake.queue_model(_sql_answer(SAFE_SQL))
    _ask(client, SAFE_Q, session_id="alice")
    assert a["session_id"] == "alice"

    alice = client.get("/v1/history", params={"session_id": "alice"}).json()
    assert alice["session_id"] == "alice"
    assert [e["question"] for e in alice["entries"]] == [SAFE_Q, "Average shipping time?"]
    assert [e["status"] for e in alice["entries"]] == ["ok", "unanswerable"]
    assert alice["entries"][0]["sql"] == SAFE_SQL
    assert alice["entries"][0]["confidence"] is not None
    assert alice["entries"][0]["row_count"] == 1

    bob = client.get("/v1/history", params={"session_id": "bob"}).json()
    assert [e["status"] for e in bob["entries"]] == ["blocked"]
    assert client.get("/v1/history", params={"session_id": "carol"}).json()["entries"] == []


def test_session_id_assigned_when_missing(client, fake):
    fake.queue_model(LLMAnswer(kind="unanswerable", reason="No shipping data."))
    body = _ask(client, "Average shipping time?")
    sid = body["session_id"]
    assert sid
    hist = client.get("/v1/history", params={"session_id": sid}).json()
    assert len(hist["entries"]) == 1


def test_history_limit(client, fake):
    for i in range(3):
        fake.queue_model(LLMAnswer(kind="unanswerable", reason="nope"))
        _ask(client, f"q{i}", session_id="s")
    hist = client.get("/v1/history", params={"session_id": "s", "limit": 2}).json()
    assert [e["question"] for e in hist["entries"]] == ["q2", "q1"]


def test_history_store_caps_sessions_and_entries():
    h = HistoryStore(max_sessions=2, max_entries=2)
    for s in ("a", "b", "c"):
        for i in range(3):
            h.add(s, {"question": f"{s}{i}"})
    assert h.get("a") == []                        # oldest session evicted
    assert [e["question"] for e in h.get("c")] == ["c2", "c1"]


def test_history_requires_session_id(client):
    assert client.get("/v1/history").status_code == 422


# ---------- schema + docs ----------
def test_schema_endpoint(client):
    r = client.get("/v1/schema")
    assert r.status_code == 200
    body = r.json()
    names = [t["name"] for t in body["tables"]]
    assert {"orders", "customers", "products", "categories", "order_items"} <= set(names)
    orders = next(t for t in body["tables"] if t["name"] == "orders")
    assert any(c["name"] == "channel" and "web" in c["sample_values"] for c in orders["columns"])
    assert "revenue" in body["glossary"]
    assert "lookup_values" not in body            # customer names stay server-side


def test_openapi_docs(client):
    spec = client.get("/openapi.json").json()
    assert {"/v1/query", "/v1/schema", "/v1/history"} <= set(spec["paths"])
    assert "post" in spec["paths"]["/v1/query"]
    assert spec["paths"]["/v1/query"]["post"].get("summary")
    assert client.get("/docs").status_code == 200


def test_pipeline_direct_use(pipeline, fake):
    fake._models.clear()
    fake._texts.clear()
    fake.queue_model(LLMAnswer(kind="unanswerable", reason="No data."))
    out = pipeline.answer("Average shipping time?")
    assert isinstance(pipeline, Pipeline)
    assert out.status is QueryStatus.UNANSWERABLE
    json.dumps(out.model_dump(mode="json"))       # serializable
