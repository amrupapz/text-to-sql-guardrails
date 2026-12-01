"""Result comparison used by scripts/smoke_generator.py (no LLM calls)."""
from datetime import date
from decimal import Decimal

from scripts.smoke_generator import _ordered, lenient_match, results_match


def test_ordered_detects_top_level_order_by_only():
    assert _ordered("SELECT a FROM t ORDER BY a")
    assert not _ordered("SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 3) s")
    assert not _ordered("SELECT a FROM t")


def test_unordered_compare_ignores_row_order_but_not_counts():
    assert results_match([[1], [2]], [[2], [1]], ordered=False)
    assert not results_match([[1], [2]], [[2], [1]], ordered=True)
    assert not results_match([[1], [1]], [[1]], ordered=False)


def test_values_are_normalized():
    assert results_match([[Decimal("1.50"), "2024-01-02"]], [[1.5, date(2024, 1, 2)]],
                         ordered=True)
    assert results_match([[3]], [[3.0]], ordered=True)
    assert not results_match([[1.5]], [[1.6]], ordered=True)


# ---------- lenient match ----------

def test_lenient_allows_extra_and_reordered_columns():
    expected = [["Ann"], ["Bob"]]
    got = [[1, "Ann", "x"], [2, "Bob", "y"]]
    assert not results_match(expected, got, ordered=False)
    assert lenient_match(expected, got, ordered=False)
    assert lenient_match([["Ann", 10]], [[10, 7, "Ann"]], ordered=True)


def test_lenient_needs_every_golden_row_and_column():
    assert not lenient_match([["Ann"], ["Bob"]], [[1, "Ann"]], ordered=False)       # row missing
    assert not lenient_match([["Ann"], ["Ann"]], [[1, "Ann"], [2, "Ann"], [3, "Bob"]],
                             ordered=False)                                        # extra row
    assert not lenient_match([["Ann", 1]], [["Ann"]], ordered=False)                # column missing
    assert not lenient_match([["Ann", 5]], [["Ann", 6, 7]], ordered=False)          # wrong value


def test_lenient_keeps_rows_together():
    # each column matches as a multiset, but the pairs differ
    expected = [["Ann", 1], ["Bob", 2]]
    assert not lenient_match(expected, [["Ann", 2], ["Bob", 1]], ordered=False)
    assert lenient_match(expected, [[2, "Bob"], [1, "Ann"]], ordered=False)


def test_lenient_respects_golden_order():
    assert not lenient_match([["a"], ["b"]], [[1, "b"], [2, "a"]], ordered=True)
    assert lenient_match([["a"], ["b"]], [[1, "b"], [2, "a"]], ordered=False)


def test_lenient_duplicate_name_rows_count_separately():
    # two customers named Ann: golden keeps both rows (ids), result merged them
    assert not lenient_match([[1, "Ann"], [2, "Ann"]], [["Ann"]], ordered=False)
    assert lenient_match([["Ann"], ["Ann"]], [[1, "Ann"], [2, "Ann"]], ordered=False)


def test_lenient_empty_results():
    assert lenient_match([], [], ordered=False)
    assert not lenient_match([], [[1]], ordered=False)
