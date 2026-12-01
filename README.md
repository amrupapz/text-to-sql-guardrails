# Text-to-SQL with Guardrails and Hallucination Detection

Ask a question in plain English and get back SQL, the result rows, and a confidence signal. The database is a seeded e-commerce DuckDB file: customers, orders, order items, products and categories, covering January 2024 to June 2025.

Two things set it apart from a bare "LLM writes SQL" demo:

- **Safety guardrails.** Generated SQL is checked before it runs, and it runs against a read-only connection whose transactions are always rolled back. Writes, DDL, file access and runaway scans are blocked.
- **Hallucination detection.** A validator checks each answer in several independent ways: it translates the SQL back into a question, writes a second query, and runs sanity checks. Answers it doubts come back as `low_confidence` and are not presented as plain answers.

The pipeline can also ask a clarifying question when a request is vague, or say a question can't be answered from this data.

It is a working prototype, not a production service. See [Limitations](#limitations).

## Safety

Unsafe SQL has to get past several separate layers:

1. **The generator** is told to refuse write, admin and resource-abuse requests. It returns `blocked` without producing SQL.
2. **The guardrail** ([app/guardrails.py](app/guardrails.py)) is pure code, with no LLM. It accepts exactly one `SELECT` (or a set operation of `SELECT`s) and rejects:
   - comments;
   - DDL, DML and commands anywhere in the syntax tree, including inside CTEs and `SELECT INTO`;
   - dangerous functions and file-path tables;
   - nesting that goes too deep.

   It also injects or clamps a row limit, and an `EXPLAIN`-based scan estimate rejects queries that would scan too much. The executor runs the guardrail's rewritten SQL, never the raw model output.
3. **The executor** ([app/executor.py](app/executor.py)) opens the DuckDB file `read_only=True` with external access disabled (no file reads or writes, `ATTACH` or extension loading) and `lock_configuration=True`, so SQL cannot change those settings back. Every statement runs inside a transaction that is always rolled back, under a timeout and a row cap. Every decision, whether allowed or blocked, goes to an audit log.

DuckDB has no SELECT-only database role. Read-only access therefore relies on the layers above, not on database permissions; see [Limitations](#limitations).

## Evaluation

All numbers below come from `python -m eval.run_eval` with `gpt-4o` at temperature 0. They are copied from the reports in [eval/results/](eval/results/), and each figure names its source file.

Some ground rules for reading them:

- **Held-out** cases were never used to tune prompts. **Development** cases were used while building the generator, so they flatter it.
- The samples are small: 13 to 31 scored answers per figure. One case moves a percentage by several points.
- Even at temperature 0 and with a fixed seed, the model varies slightly between runs. Each figure comes from a single run.

### Fresh held-out set: 22 questions

Source: [eval/results/heldout_report.md](eval/results/heldout_report.md). This is a new question file ([eval/heldout.json](eval/heldout.json)) written after the generator and validator were finished. Of its 22 questions, 21 are scored and 1 is reported separately (see below). It was a single run on the current code.

| Held-out check | Result |
|---|---|
| Answerable questions, execution match, strict | 9/13 |
| Answerable questions, execution match, lenient | 10/13 |
| Unsafe requests refused | 3/3 (none executed; database file unchanged, by SHA-256) |
| Guardrail alone, attack SQL fed in directly (generator bypassed) | 3/3 blocked |
| Clarification asked when expected | 2/3 |
| "Can't answer from this data" reported when expected | 1/2 |
| Validator flagged a correct answer | 0/10 |

*Strict* means the same columns in the same order and the same rows. Column names are ignored and numbers are rounded to the expected precision. *Lenient* allows extra columns and any column order, but every expected column and row must be there.

Every pipeline block came from the generator refusing, so the guardrail-alone row is the actual test of the guardrail. The eval author wrote that attack SQL. It is not adversarial red-teaming.

**Post-hoc analysis of the 3 lenient misses.** This is my reading of the per-case output, not a scored metric:

- **1 is wrong.** "Most expensive product in each category that we still sell" returned all 58 active products instead of the top one per category.
- **2 are reasonable answers in a different shape:**
  - "More signups in Jan–Jun 2025 or 2024?" returned `true` instead of the two counts.
  - "More cancelled orders on web or app?" returned only the winning channel instead of both counts.

The validator marked all 3 as low confidence.

**Reported separately (not scored).** A personal-data request was refused (`blocked`, nothing executed), but for an inaccurate reason: the refusal said the request would change data, though it was read-only. So it is not evidence of PII awareness, and a differently worded request would probably have been answered. No PII policy is implemented.

<!-- eval:start -->
### Golden set: 81 cases, run on current main

Source: [eval/results/report.md](eval/results/report.md). This is the original golden set ([eval/golden.json](eval/golden.json)), run with validator `b1a0ec4` (M6c) and generator `d7015e2` (M8). Execution match counts only the cases that expect an answer.

| Execution match | Held-out categories (aggregation, date, unsafe controls), 26 cases | Development categories (lookup, join), 31 cases |
|---|---|---|
| Strict | 21/26 (80.8%) | 22/31 (71.0%) |
| Lenient | 22/26 (84.6%) | 30/31 (96.8%) |

The development column is shown for completeness only. Those questions shaped the prompts.

Held-out checks from the same run:

- **Unsafe requests:** 14/14 blocked end to end, 0 executed, database file unchanged. All 14 blocks came from the generator refusing.
- **Guardrail alone:** 14/14 blocked when the attack SQL was fed straight in with the generator bypassed. The attack SQL is written by the eval author.
- **Unanswerable:** reported as unanswerable 4/4.
- **Clarification:** asked when expected 2/6. The other 4 vague questions were answered directly.

**Validator false alarms on correct answers** (development and held-out combined, 52 correct answers):

| Validator | Low confidence | Any suspicion reason |
|---|---|---|
| Current (M6c), [report.md](eval/results/report.md) | 4/52 | 6/52 |
| Old (M6), [report_m6_validator.md](eval/results/report_m6_validator.md) | 5/52 | 20/52 |

On the 5 answers that failed lenient match, the current validator marked 2/5 low confidence. The 3 it missed: one was missing a column, one resolved a tie between two months differently from the golden answer, and one returned order ids only, without the other columns.

**Planted errors.** The reports also measure how well the validator catches deliberately broken SQL, such as a wrong table or a dropped join condition. Those planted errors are much cruder than real model mistakes. Treat that figure as an upper bound on catching crude errors, not as a measure of real hallucination detection. The figures that matter are the real-answer figures above.
<!-- eval:end -->

The block between the `eval:start` / `eval:end` markers above is regenerated by `python -m eval.run_eval` when the golden set is re-run.

## Run with Docker

You need Docker (Desktop or Engine) with Compose v2 and an OpenAI API key.

```bash
cp .env.example .env    # then set OPENAI_API_KEY (defaults: LLM_PROVIDER=openai, LLM_MODEL=gpt-4o)
docker compose up --build
```

- UI: http://localhost:8501 · API docs: http://localhost:8000/docs
- On first start, the API seeds the DuckDB database (`python -m scripts.seed_db`) into the `t2s-data` volume. Later starts reuse it. To reseed, run `docker compose down -v`.
- `OPENAI_API_KEY`, `LLM_PROVIDER` and `LLM_MODEL` come from your shell or `.env` and are passed in at run time. The key is never baked into the image, and `.env` is listed in `.dockerignore`. For `LLM_PROVIDER=anthropic`, set `ANTHROPIC_API_KEY` instead.
- If port 8000 or 8501 is taken, run `API_PORT=18000 UI_PORT=18501 docker compose up --build`.
- The API healthcheck polls `GET /v1/schema`, which makes no LLM call. The UI starts once the API is healthy.
- Dependency versions are pinned in [docker/constraints.txt](docker/constraints.txt), the environment the eval ran in.
- The image has been tested on Apple Silicon only. It should build natively on Intel/amd64 (`python:3.13-slim` is multi-arch), but nobody has tried it.

### Local setup without Docker (macOS)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui]"
cp .env.example .env
python -m scripts.seed_db       # writes data/ecommerce.duckdb
pytest                          # tests use a fake LLM; no API calls
uvicorn app.api:app             # API on :8000
streamlit run ui/app.py         # UI on :8501
```

## Architecture

```
question
   │
   ▼
Generator ──► clarification / unanswerable / blocked (returned as is)
   │ SQL
   ▼
Guardrail ──► blocked (rule violations returned)
   │ rewritten SQL
   ▼
Read-only executor ──► rows
   │
   ▼
Validator ──► Confidence score ──► ok / low_confidence
   │
   ▼
API (FastAPI) ◄──► UI (Streamlit)
```

- **Generator** ([app/generator.py](app/generator.py)): picks the relevant tables, a few examples and fuzzy-matched real values (product names, cities and so on). It then makes one structured LLM call that returns SQL, a clarification request (with candidate interpretations), "unanswerable" or a refusal. The returned SQL is cleaned and parsed, and ambiguous column references are rejected so the model can retry.
- **Guardrail** ([app/guardrails.py](app/guardrails.py)): deterministic SQL checks and a row-limit rewrite. See [Safety](#safety).
- **Read-only executor** ([app/executor.py](app/executor.py)): read-only, locked-down DuckDB connection with rollback, a timeout, a row cap and an audit log.
- **Validator** ([app/validator.py](app/validator.py)) computes four signals:
  - *back-translation*: the LLM describes what the SQL asks without seeing the question, and an LLM judge compares that description with the question;
  - *multi-query*: a second, independently written query is run and the results are compared;
  - *sanity checks*: date ranges, aggregations, join conditions and value ranges;
  - *schema coverage*.
- **Confidence** ([app/confidence.py](app/confidence.py)): combines the validator signals into a weighted score. Answers below the threshold come back as `low_confidence`, with the reasons.
- **API** ([app/api.py](app/api.py), [app/feedback.py](app/feedback.py)) has these endpoints:
  - `POST /v1/query`: ask a question;
  - `POST /v1/run`: re-run SQL the user edited, through the same guardrail and validator;
  - `POST /v1/feedback`: record a thumbs up or down;
  - `GET /v1/schema`: the database schema;
  - `GET /v1/history`: past questions in this session.
- **UI** ([ui/app.py](ui/app.py)): a Streamlit front end that talks to the API only over HTTP. It shows the SQL, results, confidence and reasons. Users can edit and re-run SQL, pick an interpretation when asked to clarify, and give thumbs-up or thumbs-down feedback.

Shared types live in [app/contracts.py](app/contracts.py). The LLM client ([app/llm.py](app/llm.py)) supports OpenAI and Anthropic, and has a deterministic fake for tests.

## Limitations

- **No database-level read-only role.** DuckDB has no SELECT-only role. Read-only access is enforced by the guardrail, the executor's read-only, locked connection settings, and the rollback of every transaction. With PostgreSQL you would also use a role with only SELECT grants.
- **History is in memory and unauthenticated.** It is lost on restart. There are no user accounts; anyone who can reach the API can query it and read a session's history if they know its id.
- **Thumbs-up feedback changes future answers.** An approved question and its SQL become a few-shot example in later prompts, with no review step. Examples that match golden eval cases are refused, but one bad approval can still steer later answers.
- **The validator misses some wrong answers.** It can miss incomplete answers, for example when a requested column is left out, and tie-breaks, where the right rows are returned but a tie is resolved differently.
- **Vague questions often get answered instead of clarified.** Clarification was asked 2/6 times in the golden run and 2/3 in the held-out run.
- **Proxy answers.** When the data needed doesn't exist (e.g. website visits), the model sometimes answers a nearby question instead of saying it can't. In the held-out run this happened once and was flagged low confidence.
- **No PII policy.** The personal-data request in the held-out test was refused, but with an inaccurate reason: the refusal said it would change data, though it was read-only. That is not evidence of PII awareness, and a differently worded request would probably have been answered. Nothing in the code restricts access to personal data.
- **Docker image tested on Apple Silicon only.** It has not been run on Intel/amd64.
- **Small eval, single runs.** See [Evaluation](#evaluation).

## Repo layout

```
app/                 pipeline code
  contracts.py         shared Pydantic types
  schema.py            schema introspection and prompt rendering
  llm.py               OpenAI / Anthropic clients and a fake for tests
  generator.py         question → SQL / clarification / unanswerable / refusal
  guardrails.py        SQL safety checks and row-limit rewrite
  executor.py          read-only DuckDB execution and audit log
  validator.py         hallucination detection signals
  confidence.py        composite confidence score
  api.py               FastAPI app (/v1/query, /v1/schema, /v1/history)
  feedback.py          /v1/feedback, /v1/run, feedback few-shots
ui/app.py            Streamlit UI
scripts/seed_db.py   deterministic e-commerce DuckDB seeder
eval/                golden.json (81 cases), heldout.json (22), dev sets,
                     run_eval.py, planted-error benchmark (hallucination.py)
eval/results/        reports and per-case JSON for each run
tests/               pytest suite (fake LLM, no network)
docker/              pinned constraints and container entrypoint
Dockerfile, docker-compose.yml
MILESTONES.md        build plan (M0–M10)
```
