"""M8: Streamlit front end for the text-to-SQL API.

    uvicorn app.api:app                       # the API (M7), port 8000
    streamlit run ui/app.py                   # this UI; T2S_API_URL overrides the API URL

The UI only talks to the API over HTTP: ``/v1/query`` to ask, ``/v1/run`` to re-run
edited SQL or a chosen clarification (both go through the guardrail on the server),
``/v1/feedback`` for correct/incorrect and ``/v1/history`` for the history panel.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

import pandas as pd
import streamlit as st

API_URL = os.environ.get("T2S_API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT_S = 120

STATUS_STYLE = {
    "ok": ("✅", "Answered"),
    "low_confidence": ("⚠️", "Low confidence: check before trusting"),
    "clarification": ("❓", "Needs clarification"),
    "unanswerable": ("🚫", "The database cannot answer this"),
    "blocked": ("🛑", "Blocked"),
    "error": ("❌", "Error"),
}
SIGNALS = [("syntax", "Syntax"), ("backtranslation", "Back-translation"),
           ("sanity", "Sanity checks"), ("multiquery", "Second query agrees"),
           ("schema_coverage", "Schema coverage")]
SCORE_COLORS = (("#1e9e4a", 0.8), ("#d99a00", 0.5), ("#d33f3f", float("-inf")))
_LIMIT_INJECTED = re.compile(r"^LIMIT (\d+) injected$")


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------
class APIError(RuntimeError):
    pass


def _request(method: str, path: str, body: dict | None = None,
             params: dict | None = None) -> dict[str, Any]:
    url = API_URL + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("detail", e.reason)
        except (ValueError, AttributeError, OSError):
            detail = e.reason
        raise APIError(detail if isinstance(detail, str) else json.dumps(detail)) from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise APIError(f"API not reachable at {API_URL} ({e})") from e


def ask(question: str) -> dict[str, Any]:
    return _request("POST", "/v1/query",
                    {"question": question, "session_id": st.session_state.session_id})


def run_sql(sql: str, question: str, edited: bool = False) -> dict[str, Any]:
    """Run SQL via ``/v1/run``. ``edited`` is True only for SQL the user changed by hand;
    clarification options and history re-runs go through the same endpoint unedited."""
    resp = _request("POST", "/v1/run", {"sql": sql, "question": question,
                                        "session_id": st.session_state.session_id})
    return mark_origin(resp, edited)


def send_feedback(body: dict[str, Any]) -> dict[str, Any]:
    return _request("POST", "/v1/feedback", body)


def history() -> list[dict[str, Any]]:
    return _request("GET", "/v1/history",
                    params={"session_id": st.session_state.session_id, "limit": 50})["entries"]


# ---------------------------------------------------------------------------
# helpers (pure; no Streamlit calls)
# ---------------------------------------------------------------------------
def to_dataframe(result: dict[str, Any]) -> pd.DataFrame:
    """Rows as a DataFrame. Duplicate column names get a suffix (Arrow needs unique names)."""
    seen: dict[str, int] = {}
    cols = []
    for c in result.get("columns") or []:
        n = seen.get(c, 0)
        seen[c] = n + 1
        cols.append(c if n == 0 else f"{c}_{n + 1}")
    return pd.DataFrame(result.get("rows") or [], columns=cols)


def signal_rows(conf: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{"signal": label, "score": float(conf.get(key, 0.0))}
                         for key, label in SIGNALS])


def mark_origin(resp: dict[str, Any], edited: bool) -> dict[str, Any]:
    """``/v1/run`` always labels its SQL "Edited by the user."; keep that only for real edits."""
    return resp if edited else {**resp, "explanation": None}


def score_color(score: float) -> str:
    """Green at or above 0.8, amber from 0.5 up to 0.8, red below 0.5."""
    return next(color for color, floor in SCORE_COLORS if score >= floor)


def signal_bar_html(label: str, score: float) -> str:
    pct = min(max(score, 0.0), 1.0) * 100
    return (
        '<div style="display:flex;align-items:center;gap:0.75rem;margin:0.15rem 0">'
        f'<div style="flex:0 0 11rem">{label}</div>'
        '<div style="flex:1;height:0.6rem;background:rgba(128,128,128,0.2);'
        'border-radius:0.3rem;overflow:hidden">'
        f'<div style="width:{pct:.0f}%;height:100%;background:{score_color(score)}"></div>'
        f'</div><div style="flex:0 0 2.5rem;text-align:right">{score:.2f}</div></div>')


def visible_guardrail_warnings(resp: dict[str, Any]) -> list[str]:
    """Guardrail warnings to show. "LIMIT N injected" only matters when the result hit
    that limit: the executor never sees more than N rows then, so ``truncated`` stays
    False and a full N-row result is the only sign that rows were cut off."""
    result = resp.get("result") or {}
    out = []
    for w in (resp.get("guardrail") or {}).get("warnings") or []:
        m = _LIMIT_INJECTED.match(w)
        if m and not (result.get("truncated")
                      or (result.get("row_count") or 0) >= int(m.group(1))):
            continue
        out.append(w)
    return out


def can_mark_correct(resp: dict[str, Any]) -> bool:
    return bool(resp.get("sql")) and resp.get("status") in ("ok", "low_confidence")


def _set_response(resp: dict[str, Any]) -> None:
    st.session_state.response = resp
    st.session_state.edited_sql = resp.get("sql") or ""
    st.session_state.feedback_note = None
    st.session_state.editor_version += 1          # reset the SQL editor widget


def _call(fn, *args) -> None:
    try:
        with st.spinner("Working…"):
            _set_response(fn(*args))
    except APIError as e:
        st.session_state.flash = ("error", str(e))


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
def render_history() -> None:
    st.sidebar.header("History")
    st.sidebar.caption(f"Session `{st.session_state.session_id[:8]}`")
    if st.sidebar.button("New session", width="stretch"):
        st.session_state.session_id = uuid.uuid4().hex
        st.session_state.response = None
        st.rerun()
    try:
        entries = history()
    except APIError as e:
        st.sidebar.warning(str(e))
        return
    if not entries:
        st.sidebar.caption("No questions yet.")
    for e in entries:
        icon = STATUS_STYLE.get(e["status"], ("•", ""))[0]
        conf = f" · {e['confidence']:.0%}" if e.get("confidence") is not None else ""
        rows = f" · {e['row_count']} rows" if e.get("row_count") is not None else ""
        with st.sidebar.container(border=True):
            st.markdown(f"{icon} **{e['question']}**")
            st.caption(f"{e['status']}{conf}{rows} · {e['timestamp'][11:19]} UTC")
            c1, c2 = st.columns(2)
            if c1.button("Ask again", key=f"h_ask_{e['id']}", width="stretch"):
                _call(ask, e["question"])
                st.rerun()
            if e.get("sql") and c2.button("Re-run SQL", key=f"h_run_{e['id']}",
                                         width="stretch"):
                _call(run_sql, e["sql"], e["question"])
                st.rerun()


def render_status(resp: dict[str, Any]) -> None:
    icon, label = STATUS_STYLE.get(resp["status"], ("•", resp["status"]))
    text = f"{icon} **{label}**"
    {"ok": st.success, "low_confidence": st.warning, "clarification": st.info,
     "error": st.error, "blocked": st.error}.get(resp["status"], st.info)(text)


def render_clarification(resp: dict[str, Any]) -> None:
    c = resp["clarification"]
    st.write(c["reason"])
    st.write("Which did you mean?")
    for i, interp in enumerate(c["interpretations"]):
        if st.button(interp["label"], key=f"clar_{i}", width="stretch"):
            _call(run_sql, interp["example_sql"], f"{resp['question']} ({interp['label']})")
            st.rerun()
        with st.expander("SQL for this option", expanded=False):
            st.code(interp["example_sql"], language="sql")


def render_sql(resp: dict[str, Any]) -> None:
    st.subheader("SQL")
    st.code(resp["sql"], language="sql")
    if resp.get("explanation"):
        st.caption(resp["explanation"])
    with st.expander("Edit and re-run", expanded=False):
        edited = st.text_area("SQL", value=st.session_state.edited_sql, height=160,
                              key=f"sql_editor_{st.session_state.editor_version}",
                              label_visibility="collapsed")
        st.caption("Edited SQL goes through the same guardrail (read-only, row limit, no "
                   "file access) and validation as generated SQL.")
        if st.button("Re-run", type="primary", disabled=not edited.strip()):
            _call(run_sql, edited, resp["question"],
                  edited.strip() != (resp.get("sql") or "").strip())
            st.rerun()


def render_guardrail(resp: dict[str, Any]) -> None:
    g = resp.get("guardrail") or {}
    for v in g.get("violations") or []:
        st.error(f"Guardrail `{v['rule']}`: {v['detail']}")
    for w in visible_guardrail_warnings(resp):
        st.caption(f"⚠️ {w}")


def render_result(resp: dict[str, Any]) -> None:
    r = resp["result"]
    st.subheader("Result")
    meta = f"{r['row_count']} rows · {r['elapsed_ms']:.0f} ms"
    if r.get("truncated"):
        meta += " · truncated by the row limit"
    st.caption(meta + " · click a column header to sort")
    st.dataframe(to_dataframe(r), width="stretch", hide_index=True)


def render_confidence(resp: dict[str, Any]) -> None:
    conf = resp["confidence"]
    st.subheader("Confidence")
    c1, c2 = st.columns([1, 3])
    c1.metric("Overall", f"{conf['overall']:.0%}")
    c1.progress(min(max(conf["overall"], 0.0), 1.0))
    c2.markdown("".join(signal_bar_html(row.signal, row.score)
                        for row in signal_rows(conf).itertuples()), unsafe_allow_html=True)
    for reason in resp.get("reasons") or []:
        st.warning(reason)
    v = resp.get("validation") or {}
    with st.expander("Validation details"):
        if v.get("backtranslated_question"):
            st.write(f"**Back-translated question:** {v['backtranslated_question']}")
        for f in v.get("sanity_flags") or []:
            st.write(f"• `{f['check']}`: {f['detail']}")
        if v.get("alt_sql"):
            st.write("**Independent second query:**")
            st.code(v["alt_sql"], language="sql")
    alt = resp.get("alternative")
    if alt:
        with st.expander("⚠️ The second query got a different answer", expanded=True):
            if alt.get("divergence"):
                st.write(alt["divergence"])
            st.code(alt["sql"], language="sql")
            st.dataframe(to_dataframe(alt["result"]), width="stretch",
                         hide_index=True)


def render_feedback(resp: dict[str, Any]) -> None:
    st.subheader("Was this right?")
    note = st.session_state.feedback_note
    if note:
        (st.success if note[0] == "ok" else st.error)(note[1])
    base = {"question": resp["question"], "sql": resp.get("sql"), "status": resp["status"],
            "explanation": resp.get("explanation"),
            "confidence": (resp.get("confidence") or {}).get("overall")}
    c1, c2 = st.columns(2)
    if c1.button("👍 Correct", width="stretch",
                 disabled=not can_mark_correct(resp),
                 help="Saves this question and SQL as an example the generator learns from."):
        _feedback({**base, "verdict": "correct"},
                  "Saved as an example. Similar questions will use it.")
    with c2.popover("👎 Incorrect", width="stretch"):
        comment = st.text_input("What was wrong? (optional)", key="fb_comment")
        fix = st.text_area("Correct SQL, if you know it (optional)", key="fb_fix")
        if st.button("Submit", key="fb_submit"):
            _feedback({**base, "verdict": "incorrect", "comment": comment,
                       "expected_sql": fix or None},
                      "Saved as an eval case for review.")


def _feedback(body: dict[str, Any], ok_msg: str) -> None:
    try:
        out = send_feedback(body)
        msg = ok_msg if out.get("created") else "Already recorded."
        st.session_state.feedback_note = ("ok", msg)
    except APIError as e:
        st.session_state.feedback_note = ("error", f"Feedback not saved: {e}")
    st.rerun()


def render_response(resp: dict[str, Any]) -> None:
    st.markdown(f"#### {resp['question']}")
    render_status(resp)
    if resp.get("error"):
        st.write(resp["error"])
    if resp.get("unanswerable"):
        st.write(resp["unanswerable"]["reason"])
    if resp.get("clarification"):
        render_clarification(resp)
    if resp.get("sql"):
        render_sql(resp)
    render_guardrail(resp)
    if resp.get("result"):
        render_result(resp)
    if resp.get("confidence"):
        render_confidence(resp)
    elif resp.get("reasons"):
        for reason in resp["reasons"]:
            st.warning(reason)
    st.divider()
    render_feedback(resp)


# ---------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Ask the database", page_icon="🗄️", layout="wide")
    for k, v in {"session_id": uuid.uuid4().hex, "response": None, "edited_sql": "",
                 "editor_version": 0, "feedback_note": None, "flash": None}.items():
        st.session_state.setdefault(k, v)

    st.title("Ask the database")
    with st.form("ask", clear_on_submit=False):
        question = st.text_area("Question", placeholder="e.g. Revenue by city in 2024",
                                max_chars=2000, height=80)
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted and question.strip():
        _call(ask, question.strip())

    if st.session_state.flash:
        kind, msg = st.session_state.flash
        getattr(st, kind)(msg)
        st.session_state.flash = None

    if st.session_state.response:
        render_response(st.session_state.response)

    render_history()


if __name__ == "__main__":  # streamlit runs the script as __main__; tests import it
    main()
