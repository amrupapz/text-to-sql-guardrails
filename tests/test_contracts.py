import pytest
from pydantic import ValidationError

from app.contracts import (
    Clarification,
    GeneratedSQL,
    GoldenCase,
    Interpretation,
    QueryResponse,
    QueryStatus,
)
from app.llm import FakeLLM, LLMClient


def test_generated_sql_confidence_bounds():
    assert GeneratedSQL(sql="SELECT 1", confidence=0.9).confidence == 0.9
    with pytest.raises(ValidationError):
        GeneratedSQL(sql="SELECT 1", confidence=1.5)


def test_clarification_needs_two_interpretations():
    one = [Interpretation(label="a", example_sql="SELECT 1")]
    with pytest.raises(ValidationError):
        Clarification(reason="ambiguous", interpretations=one)


def test_query_response_roundtrip():
    r = QueryResponse(status=QueryStatus.BLOCKED, question="drop it", error="no DDL")
    assert QueryResponse.model_validate_json(r.model_dump_json()) == r


def test_golden_case_defaults():
    g = GoldenCase(id="g1", question="q", category="lookup", difficulty="easy", sql="SELECT 1")
    assert g.expected_status == QueryStatus.OK


def test_fake_llm_text_and_structured():
    fake: LLMClient = FakeLLM().queue_text("hello").queue_model(GeneratedSQL(sql="SELECT 1"))
    assert fake.complete("s", "u") == "hello"
    assert fake.structured("s", "u", GeneratedSQL).sql == "SELECT 1"
    assert [c["kind"] for c in fake.calls] == ["text", "structured"]


def test_fake_llm_type_mismatch_and_empty():
    fake = FakeLLM().queue_model(GeneratedSQL(sql="SELECT 1"))
    with pytest.raises(TypeError):
        fake.structured("s", "u", Clarification)
    with pytest.raises(RuntimeError):
        FakeLLM().complete("s", "u")
