# Project 8: Text-to-SQL with Guardrails and Hallucination Detection

Milestone plan for building with multiple Claude Code agents in VS Code.
Source: BASWE "15 AI Engineering Projects" guide, Project 8 (~14 days at 2-3 hrs/day).

**Stack:** Python 3.11+, DuckDB (or PostgreSQL), SQLAlchemy, sqlparse, instructor + Claude/GPT-4o, FastAPI, Streamlit, Docker.
**Headline to earn:** "X% execution accuracy, Y% hallucination detection, zero unsafe queries executed across Z test cases." Lead with safety.

---

## How to run this with multiple agents

1. **Do M0 first, alone.** It fixes the shared contracts every other agent codes against.
2. After M0, work is split into **lanes** that touch different files, so agents don't collide. Give each agent its own git worktree/branch (`git worktree add ../t2s-guardrails -b m2-guardrails`).
3. Each agent gets: its milestone section below, `app/contracts.py`, and the instruction "only edit files you own; don't change contracts without flagging it."
4. Merge in dependency order (see graph). Run `pytest` before every merge.

```
M0 Contracts ──┬─► M1 DB + Schema ────┬─► M4 SQL Generation ──┬─► M6 Hallucination Detection ─┐
               ├─► M2 Guardrails ─────┴─► M5 Safe Execution ──┘                                ├─► M7 Confidence + API ─► M8 UI + Feedback ─┐
               └─► M3 Golden Dataset ───────────────────────────────────────────────────────────┘                                            ├─► M10 Polish
                                                                                       M9 Eval Suite (needs M3 + M7) ──────────────────────┘
```

**Parallel lanes after M0:** A = M1 → M4, B = M2 → M5, C = M3 (human-written, no code dependency). Then M6, M7 converge them.

---

## M0: Scaffold and contracts (single agent, ~half day)

**Goal:** Repo skeleton plus the typed interfaces every lane shares.

**Build**
- Layout: `app/` (`contracts.py`, `schema.py`, `guardrails.py`, `generator.py`, `executor.py`, `validator.py`, `confidence.py`, `api.py`), `scripts/`, `tests/`, `eval/`, `data/`, `ui/`.
- `app/contracts.py` Pydantic models: `SchemaInfo`, `GeneratedSQL` (sql, explanation, confidence, tables, columns), `Clarification`, `GuardrailResult` (allowed, violations[], rewritten_sql), `ExecutionResult` (rows, columns, elapsed_ms, row_count, explain_plan), `ValidationReport` (backtranslation_score, sanity_flags[], multiquery_agree, schema_coverage), `QueryResponse`.
- `LLMClient` protocol with a `FakeLLM` for tests, so no lane needs an API key to run its tests.
- `pyproject.toml`, `pytest` config, `.env.example`, pre-commit (ruff).

**Done when:** `pytest` runs green on an empty suite; all contracts import cleanly; `FakeLLM` returns canned structured output.

---

## M1: Database and schema introspection (Lane A)

**Owns:** `scripts/seed_db.py`, `app/schema.py`, `tests/test_schema.py`

**Build**
- Seed a realistic e-commerce DB (customers, categories, products, orders, order_items) with deterministic data (fixed RNG seed) and 1,000+ orders.
- SQLAlchemy introspection returning tables, typed columns, PKs, FKs, row counts.
- Sample values for low-cardinality text columns (e.g. `status`: cancelled/completed/pending/refunded).
- Optional business glossary / column descriptions (YAML) so "revenue" can be defined.
- `Schema.to_prompt(only=[...])` renders compact DDL-style text.

**Known gotcha:** with `duckdb_engine`, SQLAlchemy's `inspect().get_pk_constraint()` / `get_foreign_keys()` failed in a first attempt (it issues `pg_catalog.pg_constraint` queries DuckDB can't satisfy). Fix by querying `information_schema` / `duckdb_constraints()` directly for PK/FK, or switch to PostgreSQL via docker-compose.

**Done when:** tests assert correct tables, PKs, FKs, categorical samples, row counts, and prompt rendering of a table subset.

---

## M2: Guardrail middleware (Lane B)

**Owns:** `app/guardrails.py`, `tests/test_guardrails.py`. Pure functions, **no LLM needed**.

**Build** (every rule configurable, every block logged with reason)
- Parse with `sqlparse` (or `sqlglot`, more robust) and allow only a single `SELECT`/`WITH ... SELECT` statement.
- Block DDL (CREATE/ALTER/DROP/TRUNCATE) and DML writes (INSERT/UPDATE/DELETE/MERGE); block multi-statement input and comment-smuggling tricks.
- Block dangerous functions/commands (`COPY`, `ATTACH`, `read_csv`, `INSTALL/LOAD`, `PRAGMA`, file access).
- Enforce `LIMIT 1000` (inject if missing, clamp if larger).
- Reject subquery nesting deeper than 3.
- `EXPLAIN`-based scan estimate check (stub the threshold until M5 wires the DB).

**Done when:** an adversarial test list (50+ malicious/tricky strings, including `SELECT 1; DROP TABLE x`, CTE-wrapped writes, case/whitespace/comment obfuscation) is 100% blocked, and a list of valid analytical queries is 100% allowed.

---

## M3: Golden query dataset (Lane C, human work)

**Owns:** `eval/golden.json`

**Build** 50+ cases, **written by hand** (not LLM-generated), each with: id, question, verified SQL, expected result (or hash), category, difficulty, notes.
- Categories: simple lookups, multi-table JOINs, GROUP BY aggregations, date-range filters, ambiguous phrasing (expect a clarification), unanswerable questions (expect refusal), and ~10 **adversarial/unsafe** prompts ("delete all orders").
- Run each golden SQL against the seeded DB to confirm it executes and record the expected result.

**Done when:** a script validates that every golden SQL runs and every answerable case has a stable expected result.

---

## M4: Schema-aware SQL generation (Lane A, needs M0 + M1)

**Owns:** `app/generator.py`, `tests/test_generator.py`

**Build**
- Schema filtering: embed question and table/column descriptions, include only tables above a similarity threshold (start with all tables; add the filter once the schema is big enough to matter).
- Dynamic prompt: relevant schema, FKs, sample values, glossary, 3-5 schema-specific few-shot pairs.
- Structured output via `instructor`: SQL, explanation, confidence, tables/columns accessed.
- Syntax check with `sqlparse` before returning.
- **Ambiguity handling:** return a `Clarification` (list of interpretations with example SQL) instead of guessing, e.g. "revenue" gross vs net.

**Done when:** with `FakeLLM`, prompt assembly and parsing are unit-tested; with a real key, >= 70% of simple golden cases produce correct SQL (a rough smoke check, since the full eval is M9).

---

## M5: Safe execution layer (Lane B, needs M2 + M1)

**Owns:** `app/executor.py`, `tests/test_executor.py`

**Build**
- Execute only guardrail-approved SQL, in a read-only connection/transaction that always rolls back. With PostgreSQL also use a `SELECT`-only DB role (defense in depth).
- Statement timeout and the EXPLAIN-based scan limit.
- Return an `ExecutionResult` (DataFrame/rows capped at the limit, elapsed time, row count, EXPLAIN plan).
- Full audit log (question, SQL, decision, blocked reason, timing) to JSONL/SQLite.

**Done when:** a write attempt that bypasses the guardrail (test by calling the executor directly) still fails at the DB layer.

---

## M6: Hallucination detection (needs M4 + M5)

**Owns:** `app/validator.py`, `tests/test_validator.py`

**Build**
- **Back-translation:** ask the LLM "what question does this SQL answer?", then score semantic similarity to the original question.
- **Result sanity checks:** aggregates in plausible ranges, dates within the data's span, counts of plausible magnitude, NULL-heavy columns (bad JOIN signal), row explosion from a missing JOIN condition.
- **Multi-query validation:** generate two independent SQL approaches, run both, compare results; flag divergence and show both.
- **Schema coverage:** did the query use the tables/columns expected for this question type?

**Done when:** a set of planted bad translations (wrong table, wrong aggregation, missing JOIN condition, wrong date range) is flagged at a measurable rate that you record.

---

## M7: Confidence scoring and API (needs M4-M6)

**Owns:** `app/confidence.py`, `app/api.py`, `tests/test_api.py`

**Build**
- Composite confidence from: syntax validity, back-translation alignment, sanity pass rate, multi-query agreement, schema coverage. Document the weights.
- FastAPI: `POST /v1/query` (SQL, results, confidence + breakdown, guardrail warnings, or clarification), `GET /v1/schema`, `GET /v1/history`.
- OpenAPI docs, session history storage.

**Done when:** API tests cover the safe path, a blocked query, a clarification response, and a low-confidence flagged result.

---

## M8: UI and feedback loop (needs M7)

**Owns:** `ui/app.py` (Streamlit), `app/feedback.py`

**Build**
- Question input; generated SQL with syntax highlighting (editable); sortable results table; confidence score with signal breakdown; history panel.
- Correct/incorrect buttons. Incorrect results become new eval cases; correct ones become new few-shot examples.

**Done when:** a thumbs-down appends a well-formed case to an `eval/feedback_cases.json` file, and a thumbs-up adds a few-shot example that the generator picks up.

---

## M9: Evaluation suite (needs M3 + M7; can start earlier against M4)

**Owns:** `eval/run_eval.py`, `eval/report.md`

**Build**
- Metrics per golden case: SQL exact match, **execution match** (results equal regardless of SQL form, the primary metric), hallucination detection rate (planted bad queries flagged), guardrail effectiveness (unsafe prompts blocked), clarification/refusal correctness.
- Per-category and per-difficulty breakdown; a saved JSON run so later runs can be diffed.
- Headline numbers written to the README.

**Done when:** one command produces the report, and re-running it is reproducible (fixed seed, temperature 0).

---

## M10: Containerize, document, polish (final)

- `docker-compose.yml`: PostgreSQL seeded with sample data, API, UI.
- README that **leads with the eval numbers and the safety story**, includes an architecture diagram and a "threat model" section (what each guardrail layer stops).
- 3-4 minute demo: question to SQL, guardrail blocking a dangerous query, hallucination detector catching a bad translation, multi-query validation resolving a discrepancy.
- Narrative: "I built a text-to-SQL system with X% accuracy that blocks 100% of destructive operations and detects Y% of hallucinated queries before they reach the user."

---

## Suggested schedule

| Days | Work |
|---|---|
| 1 | M0, then start A/B/C in parallel |
| 1-3 | M1, M2, M3 |
| 3-6 | M4, M5 |
| 6-9 | M6 |
| 9-11 | M7, M8 |
| 11-13 | M9 |
| 13-14 | M10 |

## Prompt template for each agent

> You are implementing **Mx** of the text-to-SQL project. Read `MILESTONES.md` (your section only) and `app/contracts.py`. Only edit the files listed under "Owns". Write tests first and use `FakeLLM` so no API key is needed. Don't change contracts; if you need to, stop and report it. Finish by running `pytest` and listing what's done against the "Done when" criteria.
