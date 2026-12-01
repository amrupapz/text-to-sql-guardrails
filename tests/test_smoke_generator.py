"""Result comparison used by scripts/smoke_generator.py (no LLM calls)."""
from datetime import date
from decimal import Decimal

from scripts.smoke_generator import _ordered, results_match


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
