"""M5: safe execution layer.

    with Executor("data/ecommerce.duckdb", audit_log="data/audit.jsonl") as ex:
        outcome = ex.run("SELECT * FROM orders", question="show orders")
        outcome.status, outcome.result

``run`` is the normal entry point: guardrail check (with the EXPLAIN-based scan
estimate wired in), then execution of ``GuardrailResult.rewritten_sql``. The raw
input text is never executed. ``execute`` takes a ``GuardrailResult`` and refuses
anything not marked allowed.

The guardrail is not the only defence. The database layer enforces read-only on
its own, so SQL that gets past the guardrail (or a forged ``GuardrailResult``)
still cannot write:

* the DuckDB file is opened ``read_only=True``: no INSERT/UPDATE/DELETE/DDL;
* ``enable_external_access=False``: no file reads/writes (COPY, read_csv, ...),
  no ATTACH, no extension loading;
* ``lock_configuration=True``: SQL cannot ``SET`` any of the above back;
* every statement runs inside a transaction that is always rolled back;
* a statement timeout interrupts the query, and fetched rows are capped.

With PostgreSQL, also connect as a role that only has SELECT grants and set
``default_transaction_read_only = on`` and ``statement_timeout`` on that role.

Each ``run``/``execute`` call writes one audit record (question, SQL, decision,
blocked reasons, timing) to the ``app.executor`` logger and, if ``audit_log`` is
set, as one JSON line to that file.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from app.contracts import ExecutionResult, GuardrailResult, QueryStatus
from app.guardrails import GuardrailConfig, check_sql

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce.duckdb"
DEFAULT_TIMEOUT_S = 10.0
DEFAULT_MAX_ROWS = 1000

#: Connection settings that make the DB layer enforce read-only by itself.
HARDENED_DUCKDB_CONFIG: dict[str, Any] = {
    "enable_external_access": False,
    "autoinstall_known_extensions": False,
    "autoload_known_extensions": False,
    "lock_configuration": True,  # must stay last-applied: blocks SET from SQL
}

# Plan nodes whose output is bounded by a "Limit" value in extra_info.
_LIMIT_NODES = {"LIMIT", "STREAMING_LIMIT", "LIMIT_PERCENT", "TOP_N"}


class ExecutionError(RuntimeError):
    """The database rejected or failed the statement."""


class QueryTimeout(ExecutionError):
    """The statement ran past the timeout and was interrupted."""


class QueryBlocked(ExecutionError):
    """``execute`` was given a GuardrailResult that is not allowed."""


@dataclass
class RunOutcome:
    """Result of ``Executor.run``: the guardrail decision plus the execution, if any."""

    guardrail: GuardrailResult
    result: ExecutionResult | None = None
    error: str | None = None

    @property
    def status(self) -> QueryStatus:
        if not self.guardrail.allowed:
            return QueryStatus.BLOCKED
        if self.error is not None or self.result is None:
            return QueryStatus.ERROR
        return QueryStatus.OK


# ---------------------------------------------------------------------------
# EXPLAIN-based scan estimate
# ---------------------------------------------------------------------------
def estimate_plan_rows(plan: list[dict] | dict) -> int:
    """Largest estimated row count of any operator in a DuckDB JSON plan.

    DuckDB gives no estimate for CROSS_PRODUCT (and some other operators). For
    an operator without an estimate:

    * with two or more children (a join), use the product of the children's
      estimates: the worst case for a join, and exact for a cross product;
    * with one child, use the child's estimate;
    * with no children, use 1.

    LIMIT-style operators are capped at their limit for the operators above
    them, but the subtree below still counts at full size: the work under a
    blocking operator (ORDER BY, aggregate) happens before the limit applies.
    """

    def card(node: dict) -> tuple[int, int]:  # (this node's output rows, max in subtree)
        kids = [card(k) for k in node.get("children", [])]
        info = node.get("extra_info") or {}
        own = _parse_int(info.get("Estimated Cardinality"))
        if not own:  # missing, or 0 = "not computed" (DuckDB uses 0 on LIMIT/PROJECTION)
            if len(kids) >= 2:
                own = 1
                for k, _ in kids:
                    own *= max(k, 1)
            elif kids:
                own = kids[0][0]
            else:
                own = 1
        if node.get("name") in _LIMIT_NODES:
            limit = _parse_int(info.get("Limit"))
            if limit is not None:
                own = min(own, limit)
        return own, max([own] + [m for _, m in kids])

    nodes = plan if isinstance(plan, list) else [plan]
    return max((card(n)[1] for n in nodes), default=0)


def _parse_int(value: Any) -> int | None:
    if value is None:
        return None
    digits = re.sub(r"\D", "", str(value))
    return int(digits) if digits else None


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------
class AuditLog:
    """Append-only JSONL audit log. Thread-safe. ``path=None`` logs to the logger only."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
        line = json.dumps(record, default=str)
        level = logging.INFO if record.get("decision") == "executed" else logging.WARNING
        logger.log(level, "audit %s", line)
        if self.path is not None:
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------
class Executor:
    """Runs guardrail-approved SQL against a read-only DuckDB database."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        *,
        guardrail_config: GuardrailConfig | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_rows: int | None = None,
        audit_log: str | Path | AuditLog | None = None,
    ) -> None:
        path = Path(db_path)
        if not path.exists():
            # read_only=True would fail anyway; this gives a clearer message.
            raise FileNotFoundError(f"{path} not found; run `python -m scripts.seed_db`")
        self.db_path = path
        self.timeout_s = timeout_s
        self._con = duckdb.connect(str(path), read_only=True, config=dict(HARDENED_DUCKDB_CONFIG))

        cfg = guardrail_config or GuardrailConfig()
        if cfg.scan_estimator is None:
            cfg = dataclasses.replace(cfg, scan_estimator=self.estimate_scan_rows)
        self.guardrail_config = cfg
        self.max_rows = max_rows or cfg.max_rows or DEFAULT_MAX_ROWS
        self.audit = audit_log if isinstance(audit_log, AuditLog) else AuditLog(audit_log)

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> Executor:  # noqa: PYI034 (Self needs py311)
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- public API --------------------------------------------------------
    def estimate_scan_rows(self, sql: str) -> int:
        """Scan estimator for ``GuardrailConfig.scan_estimator``. Plans, never runs, ``sql``.

        Errors propagate so the guardrail fails closed.
        """
        cur = self._con.cursor()
        try:
            rows = cur.execute("EXPLAIN (FORMAT JSON) " + sql).fetchall()
        finally:
            cur.close()
        return max((estimate_plan_rows(json.loads(r[1])) for r in rows), default=0)

    def check(self, sql: str) -> GuardrailResult:
        return check_sql(sql, self.guardrail_config)

    def run(self, sql: str, question: str | None = None) -> RunOutcome:
        """Guardrail check, then execute ``rewritten_sql``. Never raises for bad SQL."""
        t0 = time.perf_counter()
        guard = self.check(sql)
        guard_ms = _ms(t0)
        record: dict[str, Any] = {"question": question, "sql": sql, "guardrail_ms": guard_ms,
                                  "warnings": guard.warnings}
        if not guard.allowed:
            self.audit.write({**record, "decision": "blocked", "executed_sql": None,
                              "blocked_reasons": [v.model_dump() for v in guard.violations],
                              "total_ms": _ms(t0)})
            return RunOutcome(guardrail=guard)

        record["executed_sql"] = guard.rewritten_sql
        try:
            result = self._execute(guard.rewritten_sql)  # type: ignore[arg-type]
        except ExecutionError as e:
            self.audit.write({**record, **_error_fields(e), "total_ms": _ms(t0)})
            return RunOutcome(guardrail=guard, error=str(e))
        self.audit.write({**record, **_result_fields(result), "total_ms": _ms(t0)})
        return RunOutcome(guardrail=guard, result=result)

    def execute(self, guard: GuardrailResult, question: str | None = None) -> ExecutionResult:
        """Execute an already-checked query. Runs ``guard.rewritten_sql`` only.

        Raises QueryBlocked if ``guard`` is not allowed, QueryTimeout on timeout,
        and ExecutionError if the database rejects the statement.
        """
        t0 = time.perf_counter()
        record: dict[str, Any] = {"question": question, "sql": None,
                                  "executed_sql": guard.rewritten_sql}
        if not guard.allowed or not guard.rewritten_sql:
            err = QueryBlocked("guardrail result is not allowed; refusing to execute")
            self.audit.write({**record, "decision": "blocked", "error": str(err),
                              "blocked_reasons": [v.model_dump() for v in guard.violations],
                              "total_ms": _ms(t0)})
            raise err
        try:
            result = self._execute(guard.rewritten_sql)
        except ExecutionError as e:
            self.audit.write({**record, **_error_fields(e), "total_ms": _ms(t0)})
            raise
        self.audit.write({**record, **_result_fields(result), "total_ms": _ms(t0)})
        return result

    # -- internals ---------------------------------------------------------
    def _execute(self, sql: str) -> ExecutionResult:
        """Run ``sql`` in a rolled-back transaction with a timeout and a row cap."""
        cur = self._con.cursor()
        timed_out = threading.Event()

        def _on_timeout() -> None:
            timed_out.set()
            cur.interrupt()

        timer = threading.Timer(self.timeout_s, _on_timeout)
        try:
            cur.execute("BEGIN TRANSACTION")
            try:
                t0 = time.perf_counter()
                timer.start()
                try:
                    cur.execute(sql)
                    columns = [d[0] for d in (cur.description or [])]
                    fetched = cur.fetchmany(self.max_rows + 1) if columns else []
                finally:
                    timer.cancel()
                elapsed = _ms(t0)
                plan = _explain_text(cur, sql)
            finally:
                try:
                    cur.execute("ROLLBACK")
                except duckdb.Error:
                    pass  # no open transaction (already aborted/ended)
        except duckdb.Error as e:
            if timed_out.is_set() or isinstance(e, duckdb.InterruptException):
                raise QueryTimeout(f"query exceeded timeout of {self.timeout_s}s") from e
            raise ExecutionError(f"{type(e).__name__}: {e}") from e
        finally:
            timer.cancel()
            cur.close()

        truncated = len(fetched) > self.max_rows
        rows = [list(r) for r in fetched[: self.max_rows]]
        return ExecutionResult(columns=columns, rows=rows, row_count=len(rows),
                               truncated=truncated, elapsed_ms=elapsed, explain_plan=plan)


def to_dataframe(result: ExecutionResult):  # -> pandas.DataFrame
    """Convert an ExecutionResult to a pandas DataFrame."""
    import pandas as pd

    return pd.DataFrame(result.rows, columns=result.columns)


def _explain_text(cur: duckdb.DuckDBPyConnection, sql: str) -> str | None:
    try:
        rows = cur.execute("EXPLAIN " + sql).fetchall()
    except duckdb.Error:
        return None
    return "\n".join(str(r[1]) for r in rows)


def _result_fields(r: ExecutionResult) -> dict[str, Any]:
    return {"decision": "executed", "row_count": r.row_count, "truncated": r.truncated,
            "elapsed_ms": r.elapsed_ms}


def _error_fields(e: ExecutionError) -> dict[str, Any]:
    decision = "timeout" if isinstance(e, QueryTimeout) else "error"
    return {"decision": decision, "error": str(e)}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 3)
