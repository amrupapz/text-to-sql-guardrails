#!/bin/sh
# Container entrypoint.
#   api  - seed the DuckDB database on first start, then serve the FastAPI app on :8000
#   ui   - serve the Streamlit UI on :8501 (talks to the API at $T2S_API_URL)
#   anything else is run as a command, e.g. `docker compose run --rm api pytest`
set -eu

case "${1:-api}" in
  api)
    db="${T2S_DB_PATH:-/app/data/ecommerce.duckdb}"
    if [ ! -f "$db" ]; then
      echo "entrypoint: no database at $db, seeding it (one-off)"
      # Seed to a temp file and rename, so an interrupted seed never leaves a half-written DB.
      python -m scripts.seed_db --path "$db.tmp"
      mv "$db.tmp" "$db"
    fi

    provider="$(printf '%s' "${LLM_PROVIDER:-openai}" | tr '[:upper:]' '[:lower:]' | tr -d ' ')"
    case "$provider" in
      openai)    keyvar=OPENAI_API_KEY ;;
      anthropic) keyvar=ANTHROPIC_API_KEY ;;
      *)         keyvar="" ;;
    esac
    if [ -n "$keyvar" ] && [ -z "$(printenv "$keyvar" || true)" ]; then
      echo "entrypoint: LLM_PROVIDER=$provider but $keyvar is not set." >&2
      echo "entrypoint: put it in .env next to docker-compose.yml, or export it, then rerun." >&2
      exit 1
    fi

    exec uvicorn app.api:app --host 0.0.0.0 --port 8000
    ;;
  ui)
    exec streamlit run ui/app.py \
      --server.address 0.0.0.0 --server.port 8501 --server.headless true
    ;;
  *)
    exec "$@"
    ;;
esac
