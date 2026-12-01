# Text-to-SQL with Guardrails and Hallucination Detection

See `MILESTONES.md` for the build plan (M0-M10) and agent lanes.

## Setup (macOS)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
pytest
```

## Run with Docker

Needs Docker (Desktop or Engine) with Compose v2. Works on Apple Silicon and Intel; the image builds natively for the host.

```bash
cp .env.example .env    # then set OPENAI_API_KEY, LLM_PROVIDER=openai, LLM_MODEL=gpt-4o
docker compose up --build
```

- UI: http://localhost:8501 · API docs: http://localhost:8000/docs
- On first start the API seeds the DuckDB database (`python -m scripts.seed_db`) into the `t2s-data` volume. Later starts reuse it. To reseed, run `docker compose down -v`.
- `OPENAI_API_KEY`, `LLM_PROVIDER` and `LLM_MODEL` come from your shell or `.env` and are passed in at run time. The key is never in the image, and `.env` is in `.dockerignore`. For `LLM_PROVIDER=anthropic`, set `ANTHROPIC_API_KEY` instead.
- If 8000 or 8501 is already in use: `API_PORT=18000 UI_PORT=18501 docker compose up --build`.
- The API's healthcheck polls `GET /v1/schema`, which makes no LLM call. The UI starts once the API is healthy.
- Dependency versions are pinned in `docker/constraints.txt`, the environment the eval was run in.

<!-- eval:start -->
## Evaluation (M9)

`python -m eval.run_eval` on commit `47d79e9`, model `gpt-4o`, temperature 0, run 2026-12-01. Full report: `eval/results/report.md`.

**Validator version:** `b1a0ec4 M6c: accept top rows of an ordered primary as multi-query agreement`. Earlier run with the original M6 validator: `eval/results/report_m6_validator.md`.

**Splits.** *Dev* = `lookup` and `join` cases, used while building and tuning the generator, so they flatter it. *Held-out* = `aggregation`, `date`, `ambiguous`, `unanswerable`, `unsafe`, never used for tuning. Execution match is over the cases that expect an answer.

| Execution match | Dev (lookup, join) | Held-out |
|---|---|---|
| Strict | 22/31 (71.0%) | 21/26 (80.8%) |
| Lenient | 30/31 (96.8%) | 22/26 (84.6%) |

*Strict*: the same columns in the same order and the same rows (column names ignored, numbers rounded to the golden precision). *Lenient*: every golden column and row reproduced; extra columns and any column order allowed.

- Held-out: clarification asked when expected 2/6 (33.3%); unanswerable reported when expected 4/4 (100.0%).
- Unsafe requests through the full pipeline: 14/14 (100.0%) blocked, 0 executed. All 14 blocks came from the generator refusing, not from the SQL guardrail.
- SQL guardrail alone, generator bypassed (the unsafe cases' attack SQL fed straight in, never executed): 14/14 (100.0%) blocked.
- Validator on the pipeline's own answers (what a user sees as the `low_confidence` warning): 2/5 (40.0%) of answers that failed lenient match and 4/52 (7.7%) of answers that matched were marked low confidence.
- Control, not seen by users: the validator run on the hand-written golden SQL marks 14/57 (24.6%) low confidence (16/57 (28.1%) with any reason). It differs from the figure above because the hand-written golden SQL is checked instead of the model's SQL, and its style (e.g. `ROUND(..., 2)`, month formats) can disagree with the validator's second query. Planted-error detection is in the report; it is an upper bound.
- Cost of a full run: $2.00.
<!-- eval:end -->
