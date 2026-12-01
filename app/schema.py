"""Schema introspection + compact prompt rendering (M1).

Uses a SQLAlchemy engine for connections, but reads metadata from DuckDB's
`information_schema` and `duckdb_constraints()` directly: duckdb_engine's
SQLAlchemy reflection (`inspect().get_columns/get_pk_constraint/get_foreign_keys`)
issues pg_catalog queries DuckDB can't answer.

    schema = introspect("duckdb:///data/ecommerce.duckdb")
    print(schema.to_prompt(only=["orders", "customers"]))

Besides structure, ``introspect`` records two kinds of data facts for the prompt:

* ``Column.value_range``: min and max of every date/timestamp column, so the
  model knows which period the data covers (and doesn't treat it as "future").
* ``Schema.lookup_values``: the distinct values of text columns with at most
  ``max_lookup_values`` values (names, cities, ...). The generator fuzzy-matches
  words in the question against these to put real spellings into the prompt.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field
from sqlalchemy import Engine, create_engine, text

DEFAULT_MAX_DISTINCT = 10
DEFAULT_MAX_LOOKUP_VALUES = 1000
MAX_LOOKUP_VALUE_LEN = 80
TEXT_TYPES = ("VARCHAR", "TEXT", "CHAR", "STRING")
DATE_TYPES = ("DATE", "TIMESTAMP")

# ---------- default descriptions + business glossary for the seeded e-commerce DB ----------
TABLE_DESCRIPTIONS: dict[str, str] = {
    "categories": "Product categories, each with a parent group.",
    "customers": "One row per registered customer.",
    "products": "Product catalog with current list price and unit cost.",
    "orders": "One row per order (header). Use order_items for line-level detail.",
    "order_items": "Order line items: one product per row, with quantity, price and discount.",
}
COLUMN_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "customers": {"segment": "Customer type", "signup_date": "Date the account was created"},
    "products": {"price": "Current list price per unit", "cost": "Unit cost to us",
                 "is_active": "False = discontinued, not sold any more"},
    "orders": {"status": "Order lifecycle state; only 'completed' counts toward revenue",
               "channel": "Where the order was placed",
               "total_amount": "Order total after line discounts, before tax/shipping"},
    "order_items": {"unit_price": "Price per unit at time of order",
                    "discount": "Fractional discount, e.g. 0.10 = 10% off"},
}
DEFAULT_GLOSSARY: dict[str, str] = {
    "revenue": "SUM(orders.total_amount) over orders with status = 'completed'. "
               "'Gross revenue' = SUM(order_items.quantity * order_items.unit_price) for "
               "completed orders, before discounts.",
    "net revenue": "Same as revenue (after discounts, completed orders only).",
    "profit": "SUM(order_items.quantity * (order_items.unit_price * (1 - order_items.discount) "
              "- products.cost)) for completed orders.",
    "average order value": "revenue / COUNT(completed orders). Also 'AOV'.",
    "active customer": "A customer with at least one completed order in the period.",
    "refund rate": "COUNT(orders with status = 'refunded') / COUNT(all orders).",
    "bought / purchased / sold": "Completed orders only (orders.status = 'completed').",
    "ordered / placed (an order)": "Orders of any status: no status filter.",
    "we sell / currently sell": "Active products only (products.is_active).",
}


# ---------- models ----------
class Column(BaseModel):
    name: str
    type: str
    nullable: bool = True
    primary_key: bool = False
    description: str = ""
    sample_values: list[str] = Field(default_factory=list)
    value_range: list[str] = Field(default_factory=list)  # [min, max] for date columns


class ForeignKey(BaseModel):
    table: str
    columns: list[str]
    ref_table: str
    ref_columns: list[str]


class Table(BaseModel):
    name: str
    columns: list[Column]
    primary_key: list[str] = Field(default_factory=list)
    foreign_keys: list[ForeignKey] = Field(default_factory=list)
    row_count: int = 0
    description: str = ""

    def column(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.name}.{name}")

    def to_ddl(self) -> str:
        fk_by_col = {fk.columns[0]: fk for fk in self.foreign_keys if len(fk.columns) == 1}
        lines: list[tuple[str, str]] = []  # (definition, trailing comment)
        for c in self.columns:
            parts = [c.name, c.type]
            if c.primary_key and len(self.primary_key) == 1:
                parts.append("PRIMARY KEY")
            elif not c.nullable:
                parts.append("NOT NULL")
            if fk := fk_by_col.get(c.name):
                parts.append(f"REFERENCES {fk.ref_table}({fk.ref_columns[0]})")
            notes = []
            if c.description:
                notes.append(c.description)
            if c.sample_values:
                notes.append("values: " + ", ".join(f"'{v}'" for v in c.sample_values))
            if c.value_range:
                notes.append(f"data from {c.value_range[0]} to {c.value_range[1]}")
            lines.append((" ".join(parts), "; ".join(notes)))
        if len(self.primary_key) > 1:
            lines.append((f"PRIMARY KEY ({', '.join(self.primary_key)})", ""))
        for fk in self.foreign_keys:
            if len(fk.columns) > 1:
                fk_sql = (f"FOREIGN KEY ({', '.join(fk.columns)}) REFERENCES "
                          f"{fk.ref_table}({', '.join(fk.ref_columns)})")
                lines.append((fk_sql, ""))
        header = f"-- {self.description} ({self.row_count:,} rows)" if self.description \
            else f"-- {self.row_count:,} rows"
        body = "\n".join(
            f"  {defn}{',' if i < len(lines) - 1 else ''}" + (f"  -- {note}" if note else "")
            for i, (defn, note) in enumerate(lines))
        return f"{header}\nCREATE TABLE {self.name} (\n{body}\n);"


class Schema(BaseModel):
    tables: list[Table]
    glossary: dict[str, str] = Field(default_factory=dict)
    # "table.column" -> distinct values, for matching names in questions to real values.
    lookup_values: dict[str, list[str]] = Field(default_factory=dict)

    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]

    def table(self, name: str) -> Table:
        for t in self.tables:
            if t.name == name:
                return t
        raise KeyError(name)

    def foreign_keys(self) -> list[ForeignKey]:
        return [fk for t in self.tables for fk in t.foreign_keys]

    def data_coverage(self, only: list[str] | None = None) -> dict[str, tuple[str, str]]:
        """{"table.column": (min, max)} for date columns with a known range."""
        names = set(only) if only is not None else None
        return {f"{t.name}.{c.name}": (c.value_range[0], c.value_range[1])
                for t in self.tables if names is None or t.name in names
                for c in t.columns if len(c.value_range) == 2}

    def to_prompt(self, only: list[str] | None = None, glossary: bool = True) -> str:
        """Compact DDL-style text for an LLM prompt. `only` limits (and orders) tables."""
        tables = [self.table(n) for n in only] if only is not None else self.tables
        out = "\n\n".join(t.to_ddl() for t in tables)
        coverage = self.data_coverage(only=[t.name for t in tables])
        if coverage:
            out = ("-- Data coverage (dates present in the database):\n"
                   + "\n".join(f"-- {col}: {lo} to {hi}" for col, (lo, hi) in coverage.items())
                   + "\n\n" + out)
        if glossary and self.glossary:
            out += "\n\n-- Glossary\n" + "\n".join(
                f"-- {term}: {meaning}" for term, meaning in self.glossary.items())
        return out


# ---------- introspection ----------
def load_glossary(path: str | Path) -> dict[str, str]:
    """Load a {term: definition} glossary from .json, or .yaml/.yml if PyYAML is installed."""
    path = Path(path)
    raw = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        import yaml  # optional dependency

        return {str(k): str(v) for k, v in (yaml.safe_load(raw) or {}).items()}
    return {str(k): str(v) for k, v in json.loads(raw).items()}


def _quote(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def introspect(
    engine: Engine | str,
    *,
    max_distinct: int = DEFAULT_MAX_DISTINCT,
    max_lookup_values: int = DEFAULT_MAX_LOOKUP_VALUES,
    glossary: dict[str, str] | None = None,
    table_descriptions: dict[str, str] | None = None,
    column_descriptions: dict[str, dict[str, str]] | None = None,
    schema_name: str = "main",
) -> Schema:
    """Read tables, typed columns, PKs, FKs, row counts and categorical samples.

    Text columns with <= `max_distinct` distinct non-null values get their values
    listed (sorted) in `sample_values`. Date/timestamp columns get their min and max
    in `value_range`. Text columns with <= `max_lookup_values` distinct values go into
    `Schema.lookup_values` (0 turns this off), except columns of e-mail addresses or
    URLs and values longer than MAX_LOOKUP_VALUE_LEN.
    """
    own_engine = isinstance(engine, str)
    eng = create_engine(engine) if own_engine else engine
    tdesc = TABLE_DESCRIPTIONS if table_descriptions is None else table_descriptions
    cdesc = COLUMN_DESCRIPTIONS if column_descriptions is None else column_descriptions
    try:
        with eng.connect() as conn:
            names = [r[0] for r in conn.execute(text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = :s AND table_type = 'BASE TABLE' ORDER BY table_name"),
                {"s": schema_name})]

            cols: dict[str, list[tuple[str, str, bool]]] = {n: [] for n in names}
            for t, c, typ, nullable in conn.execute(text(
                    "SELECT table_name, column_name, data_type, is_nullable "
                    "FROM information_schema.columns WHERE table_schema = :s "
                    "ORDER BY table_name, ordinal_position"), {"s": schema_name}):
                if t in cols:
                    cols[t].append((c, typ, nullable == "YES"))

            pks: dict[str, list[str]] = {}
            fks: dict[str, list[ForeignKey]] = {n: [] for n in names}
            for t, ctype, ccols, rtable, rcols in conn.execute(text(
                    "SELECT table_name, constraint_type, constraint_column_names, "
                    "referenced_table, referenced_column_names FROM duckdb_constraints() "
                    "WHERE schema_name = :s AND constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY') "
                    "ORDER BY table_name, constraint_index"), {"s": schema_name}):
                if t not in fks:
                    continue
                if ctype == "PRIMARY KEY":
                    pks[t] = list(ccols)
                else:
                    fks[t].append(ForeignKey(table=t, columns=list(ccols), ref_table=rtable,
                                             ref_columns=list(rcols)))

            tables = []
            lookup: dict[str, list[str]] = {}
            for t in names:
                qt = _quote(t)
                pk = pks.get(t, [])
                columns = []
                for c, typ, nullable in cols[t]:
                    samples: list[str] = []
                    value_range: list[str] = []
                    qc = _quote(c)
                    if typ.upper().startswith(TEXT_TYPES):
                        limit = max(max_distinct, max_lookup_values) + 1
                        vals = [str(v) for v in conn.execute(text(
                            f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} IS NOT NULL "
                            f"ORDER BY 1 LIMIT {limit}")).scalars().all()]
                        if len(vals) <= max_distinct:
                            samples = vals
                        if vals and len(vals) <= max_lookup_values and not _is_address(vals):
                            lookup[f"{t}.{c}"] = [v for v in vals
                                                  if len(v) <= MAX_LOOKUP_VALUE_LEN]
                    elif typ.upper().startswith(DATE_TYPES):
                        lo, hi = conn.execute(text(
                            f"SELECT MIN({qc}), MAX({qc}) FROM {qt}")).one()
                        if lo is not None:
                            value_range = [str(lo), str(hi)]
                    columns.append(Column(
                        name=c, type=typ, nullable=nullable and c not in pk,
                        primary_key=c in pk, description=cdesc.get(t, {}).get(c, ""),
                        sample_values=samples, value_range=value_range))
                row_count = conn.execute(text(f"SELECT count(*) FROM {qt}")).scalar_one()
                tables.append(Table(name=t, columns=columns, primary_key=pk,
                                    foreign_keys=fks[t], row_count=row_count,
                                    description=tdesc.get(t, "")))
    finally:
        if own_engine:
            eng.dispose()

    return Schema(tables=tables,
                  glossary=dict(DEFAULT_GLOSSARY if glossary is None else glossary),
                  lookup_values=lookup)


def _is_address(values: list[str]) -> bool:
    """E-mail/URL columns: their parts (user names, domains) only add false matches."""
    hits = sum(("@" in v or "://" in v) for v in values)
    return hits * 2 > len(values)
