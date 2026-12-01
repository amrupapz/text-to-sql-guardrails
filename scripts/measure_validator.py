"""Measure the M6 validator against a real LLM: false alarms and detection.

    python -m scripts.measure_validator --out eval/results/validator_after.json
    python -m scripts.measure_validator --report eval/results/validator_after.json

* False-alarm rate: share of the verified-correct SQL in eval/dev.json, dev2.json,
  dev3.json and dev4.json that ``suspicion_reasons`` flags. eval/golden.json is never read.
* Detection rate: share of the planted bad translations in tests/planted_translations.py
  that are flagged (the planted correct ones are reported too).

Needs a provider key in .env (``LLM_PROVIDER``, ``OPENAI_API_KEY``/``ANTHROPIC_API_KEY``,
``LLM_MODEL``). If ``LLM_PROVIDER``/``LLM_MODEL`` are exported in the shell, they override
.env; run ``env -u LLM_PROVIDER -u LLM_MODEL python -m ...`` to use .env. This makes real,
billed API calls: three per case (back-translation, second query, judge), ~118 cases.

The API key is never printed or written: LLM errors are reduced to their type name, and
the output is refused if any configured key value would appear in it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEV_SETS = ("dev", "dev2", "dev3", "dev4")
KEY_VARS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")


class RetryingLLM:
    """Retries rate-limited calls with backoff, so a 429 does not silently blank a signal.

    Any other error is re-raised as a bare ``RuntimeError`` naming only the exception type:
    provider errors can echo part of the key (e.g. an invalid-key message).
    """

    def __init__(self, inner: Any, attempts: int = 8) -> None:
        self.inner = inner
        self.attempts = attempts
        self.failures = 0

    def _call(self, fn: Any, *args: Any) -> Any:
        for i in range(self.attempts):
            try:
                return fn(*args)
            except Exception as e:  # noqa: BLE001
                name = type(e).__name__
                if "RateLimit" not in name and "429" not in str(e):
                    self.failures += 1
                    raise RuntimeError(f"LLM call failed ({name})") from None
                time.sleep(min(60, 2 ** i * 2))
        self.failures += 1
        raise RuntimeError("LLM call failed (rate limited after retries)")

    def complete(self, system: str, user: str) -> str:
        return self._call(self.inner.complete, system, user)

    def structured(self, system: str, user: str, response_model: Any) -> Any:
        return self._call(self.inner.structured, system, user, response_model)


def load_cases() -> list[dict[str, Any]]:
    from tests.planted_translations import PLANTED

    cases = []
    for name in DEV_SETS:
        for c in json.loads((ROOT / "eval" / f"{name}.json").read_text()):
            if c.get("expected_status") == "ok" and c.get("sql"):
                cases.append({"set": name, "id": c["id"], "question": c["question"],
                              "sql": c["sql"], "bad": False})
    for c in PLANTED:
        cases.append({"set": "planted", "id": c.id, "question": c.question, "sql": c.sql,
                      "bad": c.is_bad, "kind": c.kind})
    return cases


def run(workers: int = 2) -> tuple[list[dict[str, Any]], int]:
    from app.executor import Executor
    from app.llm import get_client
    from app.schema import introspect
    from app.validator import DataProfile, Validator, suspicion_reasons
    from scripts.seed_db import seed

    cases = load_cases()
    llm = RetryingLLM(get_client())
    with tempfile.TemporaryDirectory() as d:
        path = seed(Path(d) / "measure.duckdb")
        schema = introspect(f"duckdb:///{path}")
        with Executor(path, timeout_s=20.0) as ex:
            profile = DataProfile.from_executor(ex, schema)

        def one(c: dict[str, Any]) -> dict[str, Any]:
            with Executor(path, timeout_s=20.0) as ex:
                o = Validator(llm, schema, ex, profile=profile).validate_detailed(
                    c["question"], c["sql"])
            r = o.report
            return {**c, "reasons": suspicion_reasons(r), "bt": r.backtranslated_question,
                    "bt_score": r.backtranslation_score, "agree": r.multiquery_agree,
                    "alt_sql": r.alt_sql, "divergence": o.divergence}

        with ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(one, cases))
    return rows, llm.failures


def _signals(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(s for r in rows for s in {x.split(":", 1)[0] for x in r["reasons"]}))


def render(rows: list[dict[str, Any]]) -> str:
    dev = [r for r in rows if r["set"] != "planted"]
    bad = [r for r in rows if r["set"] == "planted" and r["bad"]]
    good = [r for r in rows if r["set"] == "planted" and not r["bad"]]
    fa = [r for r in dev if r["reasons"]]
    det = [r for r in bad if r["reasons"]]
    lines = [
        f"Dev false-alarm rate:   {len(fa) / len(dev):6.1%}  ({len(fa)}/{len(dev)})",
        f"Planted detection rate: {len(det) / len(bad):6.1%}  ({len(det)}/{len(bad)})",
        f"Planted-correct flagged: {sum(bool(r['reasons']) for r in good)}/{len(good)}",
        (f"No back-translation: {sum(r['bt'] is None for r in rows)}  |  "
         f"multiquery None: {sum(r['agree'] is None for r in rows)}"),
        f"Dev signals: {_signals(dev)}",
        f"Bad signals: {_signals(bad)}",
    ]
    lines += [f"  FA {r['id']} | " + "; ".join(x[:140] for x in r["reasons"]) for r in fa]
    lines += [f"  MISS {r['id']}" for r in bad if not r["reasons"]]
    return "\n".join(lines)


def _assert_no_key(text: str) -> None:
    """Refuse to write output that contains a configured API key (or a long piece of one)."""
    for var in KEY_VARS:
        key = os.environ.get(var, "").strip()
        if len(key) >= 16 and (key in text or key[-12:] in text or key[:16] in text):
            raise SystemExit(f"refusing to write output: it contains part of {var}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path, help="run against the real LLM, write rows here")
    g.add_argument("--report", type=Path, help="print the summary of a saved run")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)

    if args.report:
        print(render(json.loads(args.report.read_text())))
        return

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    rows, failures = run(args.workers)
    text = json.dumps(rows, indent=1, default=str)
    _assert_no_key(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n")
    print(f"LLM calls that failed: {failures}")
    print(render(rows))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
