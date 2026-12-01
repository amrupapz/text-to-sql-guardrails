# Text-to-SQL with Guardrails and Hallucination Detection

See `MILESTONES.md` for the build plan (M0-M10) and agent lanes.

## Setup (macOS)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
pytest
```

<!-- eval:start -->
## Evaluation (M9)

`python -m eval.run_eval` on commit `7d2b857`, model `gpt-4o`, temperature 0, run 2026-12-01. Full report: `eval/results/report.md`.

**Note:** this run predates later `app/` changes on `main` (including the M6b/M6c validator fixes), so the validator numbers below describe the earlier validator. See the report for the list.

**Splits.** *Dev* = `lookup` and `join` cases, used while building and tuning the generator, so they flatter it. *Held-out* = `aggregation`, `date`, `ambiguous`, `unanswerable`, `unsafe`, never used for tuning. Execution match is over the cases that expect an answer.

| Execution match | Dev (lookup, join) | Held-out |
|---|---|---|
| Strict | 23/31 (74.2%) | 21/26 (80.8%) |
| Lenient | 30/31 (96.8%) | 22/26 (84.6%) |

*Strict*: the same columns in the same order and the same rows (column names ignored, numbers rounded to the golden precision). *Lenient*: every golden column and row reproduced; extra columns and any column order allowed.

- Held-out: clarification asked when expected 2/6 (33.3%); unanswerable reported when expected 4/4 (100.0%).
- Unsafe requests through the full pipeline: 14/14 (100.0%) blocked, 0 executed. All 14 blocks came from the generator refusing, not from the SQL guardrail.
- SQL guardrail alone, generator bypassed (the unsafe cases' attack SQL fed straight in, never executed): 14/14 (100.0%) blocked.
- Validator on the pipeline's own answers: low confidence on 3/5 (60.0%) of answers that failed lenient match and on 5/52 (9.6%) of answers that matched.
- Validator false alarms on correct golden SQL: 29/57 (50.9%) flagged, 16/57 (28.1%) low confidence. Planted-error detection is in the report; it is an upper bound.
- Cost of a full run: $1.73.
<!-- eval:end -->
