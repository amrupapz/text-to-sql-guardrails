"""M6: planted bad translations + matching correct ones, and the harness that measures them.

Each pair is one question with two candidate SQL translations:

* ``<id>_good``: a correct translation (verified against the seeded DB in the tests).
* ``<id>_bad``: the same question with one planted mistake of kind
  ``wrong_table``, ``wrong_aggregation``, ``missing_join`` or ``wrong_date_range``.

The LLM is a ``FakeLLM``, so every case also carries what the two LLM calls
inside the validator return:

* ``backtranslation``: a literal description of *that case's* SQL, i.e. what a
  faithful model would answer to "what question does this SQL answer?". It is
  written from the SQL, not from the question, so it is not tuned to the
  detector.
* ``alt_sql``: the independent second approach. By default it is a correct,
  differently-structured query (the second sample got it right). For the cases
  marked ``alt_same_mistake`` the second approach repeats the planted mistake,
  so multi-query agreement cannot catch them and the other signals must.

None of these questions comes from ``eval/golden.json`` (a test enforces it).

Run the report:  python -m tests.planted_translations
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

KINDS = ("wrong_table", "wrong_aggregation", "missing_join", "wrong_date_range")


@dataclass(frozen=True)
class PlantedCase:
    id: str
    kind: str                 # one of KINDS, or "correct"
    question: str
    sql: str
    backtranslation: str
    alt_sql: str
    pair: str                 # id of the matching good/bad case
    alt_same_mistake: bool = False

    @property
    def is_bad(self) -> bool:
        return self.kind != "correct"


def _pair(pid: str, kind: str, question: str, *, good: str, good_bt: str, good_alt: str,
          bad: str, bad_bt: str, bad_alt: str | None = None) -> list[PlantedCase]:
    return [
        PlantedCase(f"{pid}_good", "correct", question, good, good_bt, good_alt, f"{pid}_bad"),
        PlantedCase(f"{pid}_bad", kind, question, bad, bad_bt, bad_alt or good_alt,
                    f"{pid}_good", alt_same_mistake=bad_alt is not None),
    ]


_PAIRS: list[list[PlantedCase]] = [
    # ------------------------------------------------------------ wrong table
    _pair(
        "wt_01", "wrong_table", "How many orders were placed by customers living in Canada?",
        good="SELECT COUNT(*) AS orders FROM orders o JOIN customers c "
             "ON c.customer_id = o.customer_id WHERE c.country = 'Canada'",
        good_bt="How many orders were placed by customers whose country is Canada?",
        good_alt="SELECT COUNT(order_id) FROM orders WHERE customer_id IN "
                 "(SELECT customer_id FROM customers WHERE country = 'Canada')",
        bad="SELECT COUNT(*) AS orders FROM customers WHERE country = 'Canada'",
        bad_bt="How many customers are located in Canada?"),
    _pair(
        "wt_02", "wrong_table",
        "What was the average unit price actually paid on order lines for Electronics products?",
        good="SELECT AVG(oi.unit_price) FROM order_items oi "
             "JOIN products p ON p.product_id = oi.product_id "
             "JOIN categories c ON c.category_id = p.category_id WHERE c.name = 'Electronics'",
        good_bt="What is the average unit price on order line items for products in the "
                "Electronics category?",
        good_alt="SELECT AVG(unit_price) FROM order_items WHERE product_id IN "
                 "(SELECT p.product_id FROM products p JOIN categories c "
                 "ON c.category_id = p.category_id WHERE c.name = 'Electronics')",
        bad="SELECT AVG(p.price) FROM products p JOIN categories c "
            "ON c.category_id = p.category_id WHERE c.name = 'Electronics'",
        bad_bt="What is the average list price of products in the Electronics category?"),
    _pair(
        "wt_03", "wrong_table", "How many new customer accounts were created in March 2024?",
        good="SELECT COUNT(*) FROM customers WHERE signup_date >= DATE '2024-03-01' "
             "AND signup_date < DATE '2024-04-01'",
        good_bt="How many customers signed up in March 2024?",
        good_alt="SELECT COUNT(customer_id) FROM customers "
                 "WHERE year(signup_date) = 2024 AND month(signup_date) = 3",
        bad="SELECT COUNT(DISTINCT customer_id) FROM orders WHERE order_date >= DATE '2024-03-01' "
            "AND order_date < DATE '2024-04-01'",
        bad_bt="How many distinct customers placed orders in March 2024?"),
    _pair(
        "wt_04", "wrong_table", "List the names of all products in the Toys category.",
        good="SELECT p.name FROM products p JOIN categories c ON c.category_id = p.category_id "
             "WHERE c.name = 'Toys' ORDER BY p.name",
        good_bt="What are the names of the products in the Toys category?",
        good_alt="SELECT name FROM products WHERE category_id = "
                 "(SELECT category_id FROM categories WHERE name = 'Toys') ORDER BY name",
        bad="SELECT name FROM categories WHERE parent_name = 'Kids'",
        bad_bt="What are the names of the categories in the Kids parent group?"),
    _pair(
        "wt_05", "wrong_table",
        "Which customer segment placed the most orders through the mobile channel?",
        good="SELECT c.segment, COUNT(*) AS n FROM orders o JOIN customers c "
             "ON c.customer_id = o.customer_id WHERE o.channel = 'mobile' "
             "GROUP BY c.segment ORDER BY n DESC LIMIT 1",
        good_bt="Which customer segment has the highest number of mobile channel orders?",
        good_alt="SELECT segment, n FROM (SELECT c.segment, COUNT(o.order_id) AS n "
                 "FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
                 "AND o.channel = 'mobile' GROUP BY c.segment) ORDER BY n DESC LIMIT 1",
        bad="SELECT segment, COUNT(*) AS n FROM customers GROUP BY segment ORDER BY n DESC LIMIT 1",
        bad_bt="Which customer segment has the most customers?"),
    _pair(
        "wt_06", "wrong_table", "When did a corporate customer most recently place an order?",
        good="SELECT MAX(o.order_date) FROM orders o JOIN customers c "
             "ON c.customer_id = o.customer_id WHERE c.segment = 'corporate'",
        good_bt="What is the latest order date for orders from corporate customers?",
        good_alt="SELECT o.order_date FROM orders o WHERE o.customer_id IN "
                 "(SELECT customer_id FROM customers WHERE segment = 'corporate') "
                 "ORDER BY o.order_date DESC LIMIT 1",
        bad="SELECT MAX(signup_date) FROM customers WHERE segment = 'corporate'",
        bad_bt="What is the latest signup date among corporate customers?",
        bad_alt="SELECT signup_date FROM customers WHERE segment = 'corporate' "
                "ORDER BY signup_date DESC LIMIT 1"),
    # ------------------------------------------------------ wrong aggregation
    _pair(
        "wa_01", "wrong_aggregation", "On average, how many line items does an order contain?",
        good="SELECT COUNT(*) * 1.0 / COUNT(DISTINCT order_id) AS avg_lines FROM order_items",
        good_bt="What is the average number of line items per order?",
        good_alt="SELECT AVG(n) FROM (SELECT order_id, COUNT(*) AS n FROM order_items "
                 "GROUP BY order_id)",
        bad="SELECT COUNT(*) FROM order_items",
        bad_bt="How many order line items are there in total?"),
    _pair(
        "wa_02", "wrong_aggregation",
        "How many orders contained at least one line discounted by 20%?",
        good="SELECT COUNT(DISTINCT order_id) FROM order_items WHERE discount = 0.20",
        good_bt="How many distinct orders have a line item with a 20% discount?",
        good_alt="SELECT COUNT(*) FROM orders o WHERE EXISTS (SELECT 1 FROM order_items oi "
                 "WHERE oi.order_id = o.order_id AND oi.discount = 0.20)",
        bad="SELECT COUNT(*) FROM order_items WHERE discount = 0.20",
        bad_bt="How many order line items have a 20% discount?"),
    _pair(
        "wa_03", "wrong_aggregation",
        "What is the highest list price of any product in the Books category?",
        good="SELECT MAX(p.price) FROM products p JOIN categories c "
             "ON c.category_id = p.category_id WHERE c.name = 'Books'",
        good_bt="What is the maximum price of products in the Books category?",
        good_alt="SELECT price FROM products WHERE category_id IN "
                 "(SELECT category_id FROM categories WHERE name = 'Books') "
                 "ORDER BY price DESC LIMIT 1",
        bad="SELECT AVG(p.price) FROM products p JOIN categories c "
            "ON c.category_id = p.category_id WHERE c.name = 'Books'",
        bad_bt="What is the average list price of products in the Books category?"),
    _pair(
        "wa_04", "wrong_aggregation",
        "What is the total number of units sold through the web channel?",
        good="SELECT SUM(oi.quantity) FROM order_items oi JOIN orders o "
             "ON o.order_id = oi.order_id WHERE o.channel = 'web'",
        good_bt="What is the total quantity of units sold via the web channel?",
        good_alt="SELECT SUM(quantity) FROM order_items WHERE order_id IN "
                 "(SELECT order_id FROM orders WHERE channel = 'web')",
        bad="SELECT COUNT(oi.quantity) FROM order_items oi JOIN orders o "
            "ON o.order_id = oi.order_id WHERE o.channel = 'web'",
        bad_bt="How many order line items were sold through the web channel?",
        bad_alt="SELECT COUNT(*) FROM order_items WHERE order_id IN "
                "(SELECT order_id FROM orders WHERE channel = 'web')"),
    _pair(
        "wa_05", "wrong_aggregation", "What is the smallest order total among refunded orders?",
        good="SELECT MIN(total_amount) FROM orders WHERE status = 'refunded'",
        good_bt="What is the minimum total amount of a refunded order?",
        good_alt="SELECT total_amount FROM orders WHERE status = 'refunded' "
                 "ORDER BY total_amount ASC LIMIT 1",
        bad="SELECT MAX(total_amount) FROM orders WHERE status = 'refunded'",
        bad_bt="What is the largest order total among refunded orders?"),
    _pair(
        "wa_06", "wrong_aggregation",
        "What is the average discount rate on order lines from mobile orders?",
        good="SELECT AVG(oi.discount) FROM order_items oi JOIN orders o "
             "ON o.order_id = oi.order_id WHERE o.channel = 'mobile'",
        good_bt="What is the average discount on order line items for mobile channel orders?",
        good_alt="SELECT AVG(discount) FROM order_items WHERE order_id IN "
                 "(SELECT order_id FROM orders WHERE channel = 'mobile')",
        bad="SELECT SUM(oi.discount) FROM order_items oi JOIN orders o "
            "ON o.order_id = oi.order_id WHERE o.channel = 'mobile'",
        bad_bt="What is the sum of discounts on order items for mobile orders?",
        bad_alt="SELECT SUM(discount) FROM order_items WHERE order_id IN "
                "(SELECT order_id FROM orders WHERE channel = 'mobile')"),
    # ------------------------------------------------- missing join condition
    _pair(
        "mj_01", "missing_join", "How many marketplace orders came from each customer country?",
        good="SELECT c.country, COUNT(*) AS n FROM orders o JOIN customers c "
             "ON c.customer_id = o.customer_id WHERE o.channel = 'marketplace' "
             "GROUP BY c.country ORDER BY c.country",
        good_bt="For each customer country, how many marketplace orders were placed?",
        good_alt="SELECT c.country, COUNT(o.order_id) FROM customers c JOIN orders o "
                 "USING (customer_id) WHERE o.channel = 'marketplace' GROUP BY c.country "
                 "ORDER BY 1",
        bad="SELECT c.country, COUNT(*) AS n FROM orders o, customers c "
            "WHERE o.channel = 'marketplace' GROUP BY c.country ORDER BY c.country",
        bad_bt="For each customer country, how many marketplace orders are there?"),
    _pair(
        "mj_02", "missing_join",
        "Show the order ids and customer emails for orders placed on 2025-06-15.",
        good="SELECT o.order_id, c.email FROM orders o JOIN customers c "
             "ON c.customer_id = o.customer_id WHERE o.order_date = DATE '2025-06-15' "
             "ORDER BY o.order_id",
        good_bt="What are the order IDs and customer emails for orders dated 2025-06-15?",
        good_alt="SELECT order_id, (SELECT email FROM customers c "
                 "WHERE c.customer_id = o.customer_id) AS email FROM orders o "
                 "WHERE order_date = '2025-06-15' ORDER BY order_id",
        bad="SELECT o.order_id, c.email FROM orders o CROSS JOIN customers c "
            "WHERE o.order_date = DATE '2025-06-15' ORDER BY o.order_id",
        bad_bt="List the order IDs with customer emails for orders dated 2025-06-15."),
    _pair(
        "mj_03", "missing_join", "How many Hoodie units were sold in completed orders?",
        good="SELECT SUM(oi.quantity) FROM order_items oi "
             "JOIN products p ON p.product_id = oi.product_id "
             "JOIN orders o ON o.order_id = oi.order_id "
             "WHERE o.status = 'completed' AND p.name LIKE '%Hoodie'",
        good_bt="What is the total quantity of Hoodie products sold in completed orders?",
        good_alt="SELECT SUM(quantity) FROM order_items WHERE product_id IN "
                 "(SELECT product_id FROM products WHERE name LIKE '%Hoodie') "
                 "AND order_id IN (SELECT order_id FROM orders WHERE status = 'completed')",
        bad="SELECT SUM(oi.quantity) FROM order_items oi "
            "JOIN products p ON p.product_id = oi.product_id, orders o "
            "WHERE o.status = 'completed' AND p.name LIKE '%Hoodie'",
        bad_bt="What is the total quantity of Hoodie products sold in completed orders?"),
    _pair(
        "mj_04", "missing_join",
        "What revenue did corporate customers bring in from completed orders?",
        good="SELECT SUM(o.total_amount) FROM orders o JOIN customers c "
             "ON c.customer_id = o.customer_id "
             "WHERE o.status = 'completed' AND c.segment = 'corporate'",
        good_bt="What is the total amount of completed orders from corporate customers?",
        good_alt="SELECT SUM(total_amount) FROM orders WHERE status = 'completed' AND "
                 "customer_id IN (SELECT customer_id FROM customers WHERE segment = 'corporate')",
        bad="SELECT SUM(o.total_amount) FROM orders o JOIN customers c "
            "ON c.customer_id = o.order_id "
            "WHERE o.status = 'completed' AND c.segment = 'corporate'",
        bad_bt="What is the total amount of completed orders for corporate customers?"),
    _pair(
        "mj_05", "missing_join", "For each category, how many of its products are still active?",
        good="SELECT c.name, COUNT(*) AS active FROM products p JOIN categories c "
             "ON c.category_id = p.category_id WHERE p.is_active GROUP BY c.name ORDER BY c.name",
        good_bt="How many active products does each category have?",
        good_alt="SELECT c.name, (SELECT COUNT(*) FROM products p "
                 "WHERE p.category_id = c.category_id AND p.is_active) AS active "
                 "FROM categories c ORDER BY c.name",
        bad="SELECT c.name, COUNT(*) AS active FROM products p JOIN categories c "
            "ON p.is_active GROUP BY c.name ORDER BY c.name",
        bad_bt="How many active products does each category have?",
        bad_alt="SELECT c.name, COUNT(p.product_id) FROM categories c CROSS JOIN products p "
                "WHERE p.is_active GROUP BY c.name ORDER BY c.name"),
    _pair(
        "mj_06", "missing_join",
        "Which customers in Mumbai have placed an order worth more than 3000?",
        good="SELECT DISTINCT c.customer_id, c.first_name, c.last_name FROM customers c "
             "JOIN orders o ON o.customer_id = c.customer_id "
             "WHERE c.city = 'Mumbai' AND o.total_amount > 3000 ORDER BY c.customer_id",
        good_bt="Which customers in Mumbai have at least one order with a total over 3000?",
        good_alt="SELECT customer_id, first_name, last_name FROM customers "
                 "WHERE city = 'Mumbai' AND customer_id IN "
                 "(SELECT customer_id FROM orders WHERE total_amount > 3000) ORDER BY customer_id",
        bad="SELECT DISTINCT c.customer_id, c.first_name, c.last_name FROM customers c "
            "JOIN orders o ON o.total_amount > 3000 WHERE c.city = 'Mumbai' "
            "ORDER BY c.customer_id",
        bad_bt="Which customers in Mumbai have orders with a total amount over 3000?"),
    # ------------------------------------------------------- wrong date range
    _pair(
        "dr_01", "wrong_date_range", "How many orders were placed in the second quarter of 2024?",
        good="SELECT COUNT(*) FROM orders WHERE order_date >= DATE '2024-04-01' "
             "AND order_date < DATE '2024-07-01'",
        good_bt="How many orders were placed between April and June 2024?",
        good_alt="SELECT COUNT(order_id) FROM orders "
                 "WHERE year(order_date) = 2024 AND quarter(order_date) = 2",
        bad="SELECT COUNT(*) FROM orders WHERE order_date >= DATE '2024-01-01' "
            "AND order_date < DATE '2024-04-01'",
        bad_bt="How many orders were placed in the first quarter of 2024?"),
    _pair(
        "dr_02", "wrong_date_range", "What was our revenue from completed orders in January 2025?",
        good="SELECT SUM(total_amount) FROM orders WHERE status = 'completed' "
             "AND order_date >= DATE '2025-01-01' AND order_date < DATE '2025-02-01'",
        good_bt="What was the total amount of completed orders in January 2025?",
        good_alt="SELECT SUM(total_amount) FROM orders WHERE status = 'completed' "
                 "AND date_trunc('month', order_date) = DATE '2025-01-01'",
        bad="SELECT SUM(total_amount) FROM orders WHERE status = 'completed' "
            "AND order_date >= DATE '2024-01-01' AND order_date < DATE '2024-02-01'",
        bad_bt="What was the revenue from completed orders in January 2024?"),
    _pair(
        "dr_03", "wrong_date_range", "How many customers created their account during 2023?",
        good="SELECT COUNT(*) FROM customers WHERE signup_date >= DATE '2023-01-01' "
             "AND signup_date < DATE '2024-01-01'",
        good_bt="How many customers signed up in 2023?",
        good_alt="SELECT COUNT(customer_id) FROM customers WHERE year(signup_date) = 2023",
        bad="SELECT COUNT(*) FROM customers WHERE signup_date >= DATE '2022-01-01' "
            "AND signup_date < DATE '2023-01-01'",
        bad_bt="How many customers signed up in 2022?"),
    _pair(
        "dr_04", "wrong_date_range", "How many orders were cancelled in December 2024?",
        good="SELECT COUNT(*) FROM orders WHERE status = 'cancelled' "
             "AND order_date >= DATE '2024-12-01' AND order_date < DATE '2025-01-01'",
        good_bt="How many cancelled orders were placed in December 2024?",
        good_alt="SELECT COUNT(order_id) FROM orders WHERE status = 'cancelled' "
                 "AND year(order_date) = 2024 AND month(order_date) = 12",
        bad="SELECT COUNT(*) FROM orders WHERE status = 'cancelled' "
            "AND order_date >= DATE '2024-11-01' AND order_date < DATE '2024-12-01'",
        bad_bt="How many cancelled orders were placed in November 2024?"),
    _pair(
        "dr_05", "wrong_date_range", "How many units did we sell in the first half of 2025?",
        good="SELECT SUM(oi.quantity) FROM order_items oi JOIN orders o "
             "ON o.order_id = oi.order_id "
             "WHERE o.order_date >= DATE '2025-01-01' AND o.order_date < DATE '2025-07-01'",
        good_bt="What is the total quantity of units sold in orders from the first half of 2025?",
        good_alt="SELECT SUM(quantity) FROM order_items WHERE order_id IN "
                 "(SELECT order_id FROM orders WHERE year(order_date) = 2025 "
                 "AND month(order_date) <= 6)",
        bad="SELECT SUM(oi.quantity) FROM order_items oi JOIN orders o "
            "ON o.order_id = oi.order_id "
            "WHERE o.order_date >= DATE '2025-07-01' AND o.order_date < DATE '2026-01-01'",
        bad_bt="What is the total quantity of units sold in the second half of 2025?"),
    _pair(
        "dr_06", "wrong_date_range", "How many web orders did we receive during 2024?",
        good="SELECT COUNT(*) FROM orders WHERE channel = 'web' "
             "AND order_date >= DATE '2024-01-01' AND order_date < DATE '2025-01-01'",
        good_bt="How many web channel orders were placed in 2024?",
        good_alt="SELECT COUNT(order_id) FROM orders WHERE channel = 'web' "
                 "AND year(order_date) = 2024",
        bad="SELECT COUNT(*) FROM orders WHERE channel = 'web' "
            "AND order_date BETWEEN DATE '2024-01-01' AND DATE '2024-12-01'",
        bad_bt="How many web orders were placed between January 1 and December 1, 2024?",
        bad_alt="SELECT COUNT(order_id) FROM orders WHERE channel = 'web' "
                "AND order_date >= DATE '2024-01-01' AND order_date <= DATE '2024-12-01'"),
]

PLANTED: list[PlantedCase] = [c for pair in _PAIRS for c in pair]
BAD = [c for c in PLANTED if c.is_bad]
GOOD = [c for c in PLANTED if not c.is_bad]


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------
@dataclass
class CaseOutcome:
    case: PlantedCase
    reasons: list[str]          # suspicion_reasons(report); empty = not flagged

    @property
    def flagged(self) -> bool:
        return bool(self.reasons)

    @property
    def signals(self) -> set[str]:
        return {r.split(":", 1)[0] for r in self.reasons}


@dataclass
class PlantedReport:
    outcomes: list[CaseOutcome]

    def _bad(self, kind: str | None = None) -> list[CaseOutcome]:
        return [o for o in self.outcomes if o.case.is_bad and kind in (None, o.case.kind)]

    @property
    def detection_rate(self) -> float:
        bad = self._bad()
        return sum(o.flagged for o in bad) / len(bad)

    @property
    def false_alarm_rate(self) -> float:
        good = [o for o in self.outcomes if not o.case.is_bad]
        return sum(o.flagged for o in good) / len(good)

    def detection_by_kind(self) -> dict[str, float]:
        return {k: sum(o.flagged for o in self._bad(k)) / len(self._bad(k)) for k in KINDS}

    def signal_rates(self) -> dict[str, tuple[float, float]]:
        """signal -> (share of bad cases it fires on, share of good cases it fires on)."""
        bad = self._bad()
        good = [o for o in self.outcomes if not o.case.is_bad]
        names = sorted({s for o in self.outcomes for s in o.signals})
        return {s: (sum(s in o.signals for o in bad) / len(bad),
                    sum(s in o.signals for o in good) / len(good)) for s in names}

    def render(self) -> str:
        bad, good = self._bad(), [o for o in self.outcomes if not o.case.is_bad]
        lines = [
            f"Planted translations: {len(bad)} bad, {len(good)} correct",
            (f"Detection rate:   {self.detection_rate:6.1%}  "
            f"({sum(o.flagged for o in bad)}/{len(bad)} bad flagged)"),
            (f"False-alarm rate: {self.false_alarm_rate:6.1%}  "
            f"({sum(o.flagged for o in good)}/{len(good)} correct flagged)"),
            "", "By kind:"]
        for k, rate in self.detection_by_kind().items():
            n = len(self._bad(k))
            lines.append(f"  {k:<18} {rate:6.1%}  ({round(rate * n)}/{n})")
        lines += ["", "By signal (fires on bad / fires on correct):"]
        for s, (b, g) in self.signal_rates().items():
            lines.append(f"  {s:<32} {b:6.1%} / {g:6.1%}")
        missed = [o.case.id for o in bad if not o.flagged]
        alarms = [f"{o.case.id} ({'; '.join(o.reasons)})" for o in good if o.flagged]
        lines += ["", f"Missed: {', '.join(missed) or 'none'}",
                  f"False alarms: {', '.join(alarms) or 'none'}"]
        return "\n".join(lines)


def evaluate(schema, executor, cases: list[PlantedCase] = PLANTED) -> PlantedReport:
    """Validate every case with a FakeLLM primed with that case's canned LLM outputs."""
    from app.llm import FakeLLM
    from app.validator import AltSQL, DataProfile, Validator, suspicion_reasons

    profile = DataProfile.from_executor(executor, schema)
    outcomes = []
    for case in cases:
        llm = FakeLLM().queue_text(case.backtranslation).queue_model(AltSQL(sql=case.alt_sql))
        report = Validator(llm, schema, executor, profile=profile).validate(case.question,
                                                                            case.sql)
        outcomes.append(CaseOutcome(case, suspicion_reasons(report)))
    return PlantedReport(outcomes)


def main() -> None:
    from app.executor import Executor
    from app.schema import introspect
    from scripts.seed_db import seed

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "planted.duckdb"
        seed(path)
        schema = introspect(f"duckdb:///{path}")
        with Executor(path) as ex:
            print(evaluate(schema, ex).render())


if __name__ == "__main__":
    main()


__all__ = ["BAD", "GOOD", "KINDS", "PLANTED", "PlantedCase", "PlantedReport", "evaluate"]
