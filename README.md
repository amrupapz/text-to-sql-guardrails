# Text-to-SQL with Guardrails and Hallucination Detection

See `MILESTONES.md` for the build plan (M0-M10) and agent lanes.

## Setup (macOS)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
pytest
```
