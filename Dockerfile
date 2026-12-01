# One image for both services (API and UI); docker-compose.yml picks the command.
# python:3.13-slim is multi-arch (linux/amd64 + linux/arm64), and every pinned dependency
# ships wheels for both, so the same Dockerfile builds natively on Intel and Apple Silicon.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first so code edits don't reinstall them. Versions are pinned to the
# environment the eval was run in (docker/constraints.txt).
COPY pyproject.toml ./
COPY docker/constraints.txt docker/constraints.txt
COPY app/ app/
RUN pip install -c docker/constraints.txt ".[ui,anthropic]"

# Only what runs: seed script, UI, and the eval files the API reads at runtime
# (golden.json for the feedback leak check). No .env, no database: see .dockerignore.
COPY scripts/ scripts/
COPY ui/ ui/
COPY eval/golden.json eval/golden.json
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh

# Non-root user. /app/data is the mount point of the named volume; Docker copies this
# directory's ownership into a fresh volume, so the user can write the database there.
RUN useradd --create-home --uid 10001 --user-group app \
    && mkdir -p /app/data \
    && chown app:app /app/data \
    && chmod 0755 /usr/local/bin/entrypoint.sh
USER 10001:10001

ENV T2S_DB_PATH=/app/data/ecommerce.duckdb \
    T2S_AUDIT_LOG=/app/data/audit.jsonl \
    T2S_FEEDBACK_CASES=/app/data/feedback_cases.json \
    T2S_FEW_SHOT_FEEDBACK=/app/data/few_shot_feedback.json \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8000 8501

ENTRYPOINT ["entrypoint.sh"]
CMD ["api"]
