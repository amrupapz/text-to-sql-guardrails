"""M2: SQL guardrail middleware.

Pure functions, no LLM and no database. ``check_sql`` takes SQL text and a
``GuardrailConfig`` and returns a ``GuardrailResult``.

Layers, in order:

1. Raw-text checks: empty input, length, control characters.
2. Token checks with the dialect tokenizer: comments (comment-smuggling) and
   keywords that never belong in a read-only query (e.g. ``FOR UPDATE``,
   which the parser drops without an error).
3. Parse with sqlglot. The input must be exactly one statement, and its root
   must be a SELECT or a set operation (UNION/INTERSECT/EXCEPT) of SELECTs.
   ``WITH ... SELECT`` is a SELECT with a ``with`` arg.
4. Full AST walk: no DDL/DML/command nodes anywhere (this catches CTE-wrapped
   writes and ``SELECT INTO``), no dangerous functions, no file-path tables.
5. Subquery nesting depth.
6. Row limit: inject ``LIMIT max_rows`` on the outermost query, or clamp it.
7. Scan-estimate hook (EXPLAIN based). Stubbed until M5 passes in an estimator.

When a query is allowed, ``rewritten_sql`` is always set. It is generated
from the validated AST with comments removed, so the text that runs is the
text that was checked. The executor should run ``rewritten_sql``, not the
original input.

Every block is logged at WARNING on the ``app.guardrails`` logger with the
reasons.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

from app.contracts import GuardrailResult, Violation

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Rule names (Violation.rule values)
# ---------------------------------------------------------------------------
EMPTY_QUERY = "empty_query"
MAX_LENGTH = "max_length"
CONTROL_CHARS = "control_characters"
PARSE_ERROR = "parse_error"
MULTI_STATEMENT = "multi_statement"
NOT_SELECT = "not_select"
NO_DDL = "no_ddl"
NO_DML = "no_dml"
DANGEROUS_COMMAND = "dangerous_command"
DANGEROUS_FUNCTION = "dangerous_function"
FILE_ACCESS = "file_access"
COMMENT = "comment"
FORBIDDEN_KEYWORD = "forbidden_keyword"
MAX_SUBQUERY_DEPTH = "max_subquery_depth"
SCAN_ESTIMATE = "scan_estimate"

#: Structural rules. ``disabled_rules`` cannot turn these off.
CORE_RULES = frozenset(
    {EMPTY_QUERY, PARSE_ERROR, MULTI_STATEMENT, NOT_SELECT, NO_DDL, NO_DML, DANGEROUS_COMMAND}
)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_BLOCKED_FUNCTIONS = frozenset(
    {
        # file / remote readers (DuckDB)
        "glob",
        "parquet_scan",
        "parquet_metadata",
        "parquet_schema",
        "parquet_file_metadata",
        "parquet_kv_metadata",
        "sniff_csv",
        "iceberg_scan",
        "iceberg_metadata",
        "iceberg_snapshots",
        "delta_scan",
        "json_scan",
        "csv_scan",
        "http_get",
        "http_post",
        # running arbitrary SQL from a string
        "query",
        "query_table",
        # settings, environment, secrets
        "current_setting",
        "set_config",
        "getenv",
        "getvariable",
        "which_secret",
        # extensions / side effects
        "load_extension",
        "checkpoint",
        "force_checkpoint",
        "sleep",
        "sleep_ms",
        # postgres-style file and large-object access
        "lo_import",
        "lo_export",
        "dblink",
        "dblink_exec",
    }
)

DEFAULT_BLOCKED_FUNCTION_PREFIXES = (
    "read_",  # read_csv, read_parquet, read_json, read_text, read_blob, ...
    "pragma_",  # pragma_* table functions
    "duckdb_",  # duckdb_secrets(), duckdb_settings(), duckdb_extensions(), ...
    "sqlite_",  # sqlite_scan / sqlite_attach
    "postgres_",  # postgres_scan / postgres_attach / postgres_query
    "mysql_",
    "pg_",  # pg_read_file, pg_ls_dir, pg_sleep, ...
)

# Keyword tokens that never belong in a read-only SELECT. Matched on token
# type, so string literals and quoted identifiers are never matched.
DEFAULT_FORBIDDEN_TOKENS = frozenset(
    {
        TokenType.INSERT,
        TokenType.UPDATE,
        TokenType.DELETE,
        TokenType.MERGE,
        TokenType.DROP,
        TokenType.CREATE,
        TokenType.ALTER,
        TokenType.TRUNCATE,
        TokenType.GRANT,
        TokenType.COPY,
        TokenType.PRAGMA,
        TokenType.INSTALL,
        TokenType.ATTACH,
        TokenType.DETACH,
        TokenType.EXECUTE,
        TokenType.INTO,
    }
)

# Characters that make a single table identifier look like a path or URL.
# DuckDB "replacement scans" read files for FROM 'x.csv' and FROM "x.csv".
_FILEISH_CHARS = set("./\\:*~?")

# Root node classes and the rule they break.
_DDL_NODES: tuple[type[exp.Expression], ...] = tuple(
    c
    for c in (
        getattr(exp, n, None)
        for n in (
            "Create",
            "Drop",
            "Alter",
            "AlterTable",
            "TruncateTable",
            "Comment",
            "RenameTable",
            "Grant",
            "Revoke",
        )
    )
    if c is not None
)
_DML_NODES: tuple[type[exp.Expression], ...] = (exp.Insert, exp.Update, exp.Delete, exp.Merge)
_COMMAND_NODES: tuple[type[exp.Expression], ...] = tuple(
    c
    for c in (
        getattr(exp, n, None)
        for n in (
            "Command",
            "Copy",
            "Pragma",
            "Set",
            "Use",
            "Transaction",
            "Commit",
            "Rollback",
            "Attach",
            "Detach",
            "Install",
            "Describe",
            "Show",
            "LoadData",
            "Analyze",
            "Summarize",
            "Export",
            "Kill",
            "Refresh",
            "Cache",
            "Uncache",
        )
    )
    if c is not None
)
_DDL_COMMAND_WORDS = {"CREATE", "DROP", "ALTER", "TRUNCATE", "GRANT", "REVOKE", "COMMENT"}
_DML_COMMAND_WORDS = {"INSERT", "UPDATE", "DELETE", "MERGE", "UPSERT", "REPLACE"}

ScanEstimator = Callable[[str], "int | float | None"]


@dataclass(frozen=True)
class GuardrailConfig:
    """Settings for every guardrail rule.

    Set a numeric limit to ``None`` to turn that rule off. Non-core rules can
    also be turned off by name with ``disabled_rules`` (see ``CORE_RULES``).
    """

    dialect: str = "duckdb"
    max_sql_length: int | None = 20_000
    max_rows: int | None = 1000
    max_subquery_depth: int | None = 3
    allow_comments: bool = False
    blocked_functions: frozenset[str] = DEFAULT_BLOCKED_FUNCTIONS
    blocked_function_prefixes: tuple[str, ...] = DEFAULT_BLOCKED_FUNCTION_PREFIXES
    extra_blocked_functions: frozenset[str] = frozenset()
    forbidden_tokens: frozenset[TokenType] = DEFAULT_FORBIDDEN_TOKENS
    block_file_tables: bool = True
    # EXPLAIN-based scan check. M5 supplies ``scan_estimator(sql) -> est_rows``.
    # Until then the threshold is a stub and the check is skipped with a warning.
    max_scan_rows: int | None = 10_000_000
    scan_estimator: ScanEstimator | None = None
    disabled_rules: frozenset[str] = field(default_factory=frozenset)


DEFAULT_CONFIG = GuardrailConfig()


class _Collector:
    def __init__(self, config: GuardrailConfig) -> None:
        self.config = config
        self.violations: list[Violation] = []
        self.warnings: list[str] = []

    def block(self, rule: str, detail: str) -> None:
        if rule in self.config.disabled_rules and rule not in CORE_RULES:
            return
        if not any(v.rule == rule and v.detail == detail for v in self.violations):
            self.violations.append(Violation(rule=rule, detail=detail))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def check_sql(sql: str, config: GuardrailConfig | None = None) -> GuardrailResult:
    """Check ``sql`` against every guardrail. Returns a GuardrailResult.

    If allowed, ``rewritten_sql`` holds the SQL to run: the validated AST
    regenerated with the row limit applied and comments removed.
    """
    cfg = config or DEFAULT_CONFIG
    c = _Collector(cfg)
    rewritten = _run(sql, cfg, c)

    if c.violations:
        logger.warning(
            "guardrail blocked query: %s | sql=%r",
            "; ".join(f"{v.rule}: {v.detail}" for v in c.violations),
            (sql or "")[:500],
        )
        return GuardrailResult(allowed=False, violations=c.violations, warnings=c.warnings)

    logger.debug("guardrail allowed query: %r -> %r", sql, rewritten)
    return GuardrailResult(allowed=True, rewritten_sql=rewritten, warnings=c.warnings)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _run(sql: str, cfg: GuardrailConfig, c: _Collector) -> str | None:
    if not isinstance(sql, str) or not sql.strip():
        c.block(EMPTY_QUERY, "query is empty")
        return None
    if cfg.max_sql_length is not None and len(sql) > cfg.max_sql_length:
        c.block(MAX_LENGTH, f"query is {len(sql)} chars, max is {cfg.max_sql_length}")
        return None
    bad = sorted({hex(ord(ch)) for ch in sql if ord(ch) < 32 and ch not in "\t\n\r"})
    if bad:
        c.block(CONTROL_CHARS, f"control characters not allowed: {', '.join(bad)}")
        return None

    # --- tokens: comments and forbidden keywords ---
    dialect = sqlglot.Dialect.get_or_raise(cfg.dialect)
    try:
        tokens = dialect.tokenize(sql)
    except SqlglotError as e:
        c.block(PARSE_ERROR, f"could not tokenize: {_short(e)}")
        return None

    _check_comments(sql, tokens, cfg, c)
    for tok in tokens:
        if tok.token_type in cfg.forbidden_tokens:
            c.block(FORBIDDEN_KEYWORD, f"keyword {tok.text.upper()!r} is not allowed")

    # --- parse: exactly one statement ---
    try:
        statements = [s for s in sqlglot.parse(sql, read=cfg.dialect) if s is not None]
    except SqlglotError as e:
        # A parse failure after a ';' almost always means a stacked statement.
        if any(t.token_type == TokenType.SEMICOLON for t in tokens[:-1]):
            c.block(MULTI_STATEMENT, "multiple statements are not allowed")
        c.block(PARSE_ERROR, f"could not parse: {_short(e)}")
        return None

    if not statements:
        c.block(EMPTY_QUERY, "no SQL statement found")
        return None
    if len(statements) > 1:
        c.block(MULTI_STATEMENT, f"expected 1 statement, got {len(statements)}")
        for s in statements:
            _check_tree(s, cfg, c)
        return None

    root = statements[0]
    while isinstance(root, exp.Subquery) and not root.args.get("alias"):
        root = root.this

    # --- the whole tree ---
    _check_root(root, c)
    _check_tree(root, cfg, c)
    if c.violations:
        return None

    # --- rewrite: row limit ---
    if cfg.max_rows is not None:
        _apply_row_limit(root, cfg.max_rows, c)

    rewritten = root.sql(dialect=cfg.dialect, comments=False)

    # --- EXPLAIN-based scan estimate ---
    _check_scan_estimate(rewritten, cfg, c)
    return rewritten


def _check_comments(sql: str, tokens: list, cfg: GuardrailConfig, c: _Collector) -> None:
    has_comment = any(t.comments for t in tokens)
    # MySQL executable comments / optimizer hints run code inside a "comment".
    # Block them even when comments are allowed. Plain text search, so a
    # string literal containing "/*!" is also blocked (fail closed).
    if "/*!" in sql or "/*+" in sql:
        c.block(COMMENT, "executable comments / optimizer hints are not allowed")
    if has_comment and not cfg.allow_comments:
        c.block(COMMENT, "SQL comments are not allowed")


def _check_root(root: exp.Expression, c: _Collector) -> None:
    if isinstance(root, (exp.Select, exp.SetOperation)):
        if isinstance(root, exp.SetOperation):
            for leaf in _set_op_leaves(root):
                if not isinstance(leaf, exp.Select):
                    c.block(NOT_SELECT, f"set operation branch is {_kind(leaf)}, not SELECT")
        return
    rule = _rule_for_node(root) or NOT_SELECT
    c.block(rule, f"only SELECT queries are allowed, got {_kind(root)}")
    if rule != NOT_SELECT:
        c.block(NOT_SELECT, f"statement type {_kind(root)} is not SELECT")


def _check_tree(root: exp.Expression, cfg: GuardrailConfig, c: _Collector) -> None:
    blocked = cfg.blocked_functions | {f.lower() for f in cfg.extra_blocked_functions}
    for node in root.walk():
        rule = _rule_for_node(node)
        if rule is not None and node is not root:
            c.block(rule, f"{_kind(node)} is not allowed inside a query")

        if isinstance(node, exp.Into):
            c.block(NO_DDL, "SELECT ... INTO creates a table")
        if isinstance(node, exp.Lock):
            c.block(NO_DML, "locking clauses (FOR UPDATE/SHARE) are not allowed")

        if isinstance(node, exp.Func):
            name = _func_name(node)
            if name in blocked or name.startswith(cfg.blocked_function_prefixes):
                c.block(DANGEROUS_FUNCTION, f"function {name}() is not allowed")

        if cfg.block_file_tables and isinstance(node, exp.Table):
            _check_table(node, c)

    if cfg.max_subquery_depth is not None:
        depth = _max_select_depth(root)
        if depth > cfg.max_subquery_depth:
            c.block(
                MAX_SUBQUERY_DEPTH,
                f"subquery nesting depth {depth} exceeds max {cfg.max_subquery_depth}",
            )


def _check_table(node: exp.Table, c: _Collector) -> None:
    if not isinstance(node.this, exp.Identifier):
        # Table functions (read_csv(...)) are checked as Func nodes.
        if isinstance(node.this, exp.Literal):
            c.block(FILE_ACCESS, f"string literal as table is not allowed: {node.this.name!r}")
        return
    for part in node.parts:
        name = part.name
        if any(ch in _FILEISH_CHARS for ch in name):
            c.block(FILE_ACCESS, f"table name looks like a file path or URL: {name!r}")


def _apply_row_limit(root: exp.Expression, max_rows: int, c: _Collector) -> None:
    current = root.args.get("limit")
    if current is None:
        root.set("limit", _limit_node(max_rows))
        c.warnings.append(f"LIMIT {max_rows} injected")
        return

    value = _literal_limit(current)
    if value is None:
        root.set("limit", _limit_node(max_rows))
        c.warnings.append(f"non-literal LIMIT replaced with LIMIT {max_rows}")
    elif value > max_rows:
        root.set("limit", _limit_node(max_rows))
        c.warnings.append(f"LIMIT {value} clamped to {max_rows}")
    elif isinstance(current, exp.Fetch):
        root.set("limit", _limit_node(value))


def _check_scan_estimate(sql: str, cfg: GuardrailConfig, c: _Collector) -> None:
    if cfg.max_scan_rows is None or SCAN_ESTIMATE in cfg.disabled_rules:
        return
    if cfg.scan_estimator is None:
        c.warnings.append("scan estimate check skipped: no EXPLAIN estimator configured (stub)")
        return
    try:
        estimate = cfg.scan_estimator(sql)
    except Exception as e:  # noqa: BLE001 - fail closed on any estimator error
        c.block(SCAN_ESTIMATE, f"scan estimate failed: {_short(e)}")
        return
    if estimate is None:
        c.warnings.append("scan estimate unavailable")
    elif estimate > cfg.max_scan_rows:
        c.block(
            SCAN_ESTIMATE,
            f"estimated scan of {int(estimate):,} rows exceeds max {cfg.max_scan_rows:,}",
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _rule_for_node(node: exp.Expression) -> str | None:
    if isinstance(node, _DML_NODES):
        return NO_DML
    if isinstance(node, _DDL_NODES):
        return NO_DDL
    if isinstance(node, _COMMAND_NODES):
        if isinstance(node, exp.Command):
            word = str(node.this or "").strip().split(" ")[0].upper()
            if word in _DDL_COMMAND_WORDS:
                return NO_DDL
            if word in _DML_COMMAND_WORDS:
                return NO_DML
        return DANGEROUS_COMMAND
    return None


def _func_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return node.sql_name().lower()


def _max_select_depth(root: exp.Expression) -> int:
    """Deepest number of SELECTs that enclose another SELECT.

    Subqueries in FROM, WHERE/IN/EXISTS, scalar subqueries and CTE bodies each
    add one level. UNION branches do not.
    """
    deepest = 0
    for sel in root.find_all(exp.Select):
        depth, parent = 0, sel.parent
        while parent is not None:
            if isinstance(parent, exp.Select):
                depth += 1
            parent = parent.parent
        deepest = max(deepest, depth)
    return deepest


def _set_op_leaves(node: exp.Expression) -> list[exp.Expression]:
    if isinstance(node, exp.SetOperation):
        return _set_op_leaves(node.left) + _set_op_leaves(node.right)
    while isinstance(node, exp.Subquery):
        node = node.this
    return [node]


def _literal_limit(limit: exp.Expression) -> int | None:
    if not isinstance(limit, (exp.Fetch, exp.Limit)):
        return None
    count = limit.args.get("count") if isinstance(limit, exp.Fetch) else limit.expression
    # PERCENT / WITH TIES / LIMIT BY change the meaning of the number.
    opts = limit.args.get("limit_options")
    flags = [limit.args.get(k) for k in ("percent", "with_ties", "by")]
    if opts is not None:
        flags += [opts.args.get("percent"), opts.args.get("with_ties")]
    if any(flags):
        return None
    if isinstance(count, exp.Literal) and not count.is_string:
        try:
            value = int(count.this)
        except ValueError:
            return None
        return value if value >= 0 else None
    return None


def _limit_node(n: int) -> exp.Limit:
    return exp.Limit(expression=exp.Literal.number(n))


def _kind(node: exp.Expression) -> str:
    if isinstance(node, exp.Command):
        return str(node.this or "COMMAND").upper()
    return type(node).__name__.upper()


def _short(e: BaseException) -> str:
    return " ".join(str(e).split())[:200]
