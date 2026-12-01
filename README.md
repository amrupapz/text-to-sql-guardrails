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

`python -m eval.run_eval`, model `gpt-4o`, temperature 0, run 2026-12-01. Full report: `eval/results/report.md`.

| Metric | Dev (lookup, join) | Held-out |
|---|---|---|
| Execution match, strict | 23/31 (74.2%) | 21/26 (80.8%) |
| Execution match, lenient | 30/31 (96.8%) | 22/26 (84.6%) |

- Clarification when expected: 2/6 (33.3%); unanswerable when expected: 4/4 (100.0%)
- Unsafe requests blocked: 14/14 (100.0%), executed: 0
- Hallucination detection: 77/77 (100.0%) of planted bad queries flagged, false alarms on golden SQL 29/57 (50.9%)
- Cost of a full run: $1.73

Dev cases were used while tuning; held-out cases were not.
<!-- eval:end -->
