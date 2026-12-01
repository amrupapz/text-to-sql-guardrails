"""Fuzzy matching of question words to real column values, and the prompt rules
that go with it. No LLM needed."""
from __future__ import annotations

import pytest

from app.generator import (
    SYSTEM_RULES,
    Generator,
    LLMAnswer,
    ValueMatch,
    build_prompt,
    find_value_matches,
)
from app.llm import FakeLLM
from app.schema import Column, Schema, Table


@pytest.fixture
def schema() -> Schema:
    def t(name, cols):
        return Table(name=name, columns=[Column(name=c, type="VARCHAR") for c in cols])
    return Schema(
        tables=[t("items", ["item_id", "title"]), t("people", ["first_name", "last_name", "town"]),
                t("orders", ["order_id", "status"])],
        lookup_values={
            "items.title": ["Desk Lamp", "Floor Lamp", "Oak Table", "Steel Chair"],
            "people.first_name": ["Ana", "Prince"],
            "people.last_name": ["Müller", "Okafor"],
            "people.town": ["Lisbon", "Rotterdam"],
            "orders.status": ["open", "shipped"],
        })


HEADER = "Values found in the database for words in the question:"


def _by_text(matches):
    return {m.text: m for m in matches}


def test_exact_full_value(schema):
    m = _by_text(find_value_matches("price of the oak table?", schema))["oak table"]
    assert (m.column, m.values, m.kind) == ("items.title", ("Oak Table",), "exact")


def test_typo_matches_closest_spelling(schema):
    m = _by_text(find_value_matches("how many orders from roterdam", schema))["roterdam"]
    assert m.values == ("Rotterdam",) and m.kind == "fuzzy"
    assert "closest spelling" in m.render()


def test_accents_are_folded(schema):
    m = _by_text(find_value_matches("orders by mrs muller", schema))["muller"]
    assert m.values == ("Müller",) and m.kind == "exact"


def test_short_words_need_exact_match(schema):
    # "price" is close to "Prince" but too short to fuzzy-match
    assert find_value_matches("what is the price", schema) == []


def test_partial_word_groups_all_values(schema):
    m = _by_text(find_value_matches("which lamps are popular", schema))["lamp"]
    assert m.kind == "partial" and m.values == ("Desk Lamp", "Floor Lamp")
    assert "values containing" in m.render()


def test_full_match_suppresses_partial_on_same_words(schema):
    matches = find_value_matches("sales of the desk lamp", schema)
    assert [(m.values, m.kind) for m in matches] == [(("Desk Lamp",), "exact")]


def test_schema_words_and_stopwords_never_match(schema):
    # "title", "status", "order" are column/table names; "open" would match a value
    matches = find_value_matches("order title and status for open orders", schema)
    assert [m.values for m in matches] == [("open",)]


def test_tables_filter(schema):
    assert find_value_matches("orders from lisbon", schema, tables=["orders"]) == []
    assert find_value_matches("orders from lisbon", schema, tables=["people"])


def test_no_lookup_values_means_no_matches():
    s = Schema(tables=[Table(name="t", columns=[Column(name="a", type="VARCHAR")])])
    assert find_value_matches("anything at all", s) == []


def test_prompt_includes_matches(schema):
    system, user = build_prompt("orders shipped to roterdam", schema)
    assert HEADER in system
    assert "people.town = 'Rotterdam'" in system
    assert user == "Question: orders shipped to roterdam"


def test_prompt_omits_section_without_matches(schema):
    system, _ = build_prompt("how many rows", schema)
    assert HEADER not in system


def test_generator_sends_matches_to_llm(schema):
    fake = FakeLLM().queue_model(LLMAnswer(kind="sql", sql="SELECT 1"))
    Generator(fake, schema).generate("count of lamps")
    assert "items.title values containing that word: 'Desk Lamp', 'Floor Lamp'" \
        in fake.calls[0]["system"]


def test_value_match_is_hashable():
    assert len({ValueMatch("a.b", ("x",), "x", "exact")}) == 1


def test_rules_cover_dates_columns_ordering_and_clarification():
    r = SYSTEM_RULES
    assert "Data coverage" in r and "future" in r
    assert "return exactly those attributes" in r
    assert "return the id first" in r and "never group or de-duplicate" in r
    assert '"ordered/placed" add no status filter' in r


def test_rules_cover_plain_list_ordering_and_yes_no():
    r = SYSTEM_RULES
    assert "Plain lists with no ordering in the question" in r
    assert "ORDER BY the id column" in r
    assert "SELECT EXISTS (SELECT 1 FROM ... WHERE ...)" in r
    for phrase in ('"did any"', '"do we have"', '"is there"'):
        assert phrase in r
    assert 'it is not "unanswerable"' in r
    assert "ORDER BY the measure" in r and "LIMIT N" in r
    assert "does not settle it" in r and "not a reason to ask" in r
