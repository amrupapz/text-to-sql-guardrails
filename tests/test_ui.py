"""Pure helpers in the Streamlit UI (ui/app.py). No server, no Streamlit session."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
_spec = importlib.util.spec_from_file_location(
    "ui_app", Path(__file__).resolve().parents[1] / "ui" / "app.py")
ui = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ui)

GREEN, AMBER, RED = (c for c, _ in ui.SCORE_COLORS)


# --- (1) "Edited by the user." only for real edits ------------------------
def test_unedited_run_drops_the_edit_label():
    resp = {"sql": "SELECT 1", "explanation": "Edited by the user."}
    assert ui.mark_origin(resp, edited=False)["explanation"] is None
    assert resp["explanation"] == "Edited by the user."  # input not mutated


def test_edited_run_keeps_the_edit_label():
    resp = {"sql": "SELECT 1", "explanation": "Edited by the user."}
    assert ui.mark_origin(resp, edited=True)["explanation"] == "Edited by the user."


# --- (2) signal bars coloured by score --------------------------------------
@pytest.mark.parametrize("score,color", [
    (1.0, GREEN), (0.8, GREEN), (0.79, AMBER), (0.5, AMBER), (0.49, RED), (0.0, RED)])
def test_score_color_thresholds(score, color):
    assert ui.score_color(score) == color


def test_signal_bar_uses_score_color_and_clamps_width():
    html = ui.signal_bar_html("Syntax", 1.3)
    assert GREEN in html and "width:100%" in html
    assert RED in ui.signal_bar_html("Syntax", 0.2)


# --- (3) "LIMIT N injected" only when the limit was hit ---------------------
def _resp(row_count, truncated=False, warnings=("LIMIT 1000 injected",)):
    return {"guardrail": {"warnings": list(warnings)},
            "result": {"row_count": row_count, "truncated": truncated}}


def test_limit_warning_hidden_when_result_under_limit():
    assert ui.visible_guardrail_warnings(_resp(12)) == []


def test_limit_warning_shown_when_result_hits_limit():
    assert ui.visible_guardrail_warnings(_resp(1000)) == ["LIMIT 1000 injected"]


def test_limit_warning_shown_when_truncated():
    assert ui.visible_guardrail_warnings(_resp(5, truncated=True)) == ["LIMIT 1000 injected"]


def test_limit_warning_hidden_without_result():
    assert ui.visible_guardrail_warnings({"guardrail": {"warnings": ["LIMIT 1000 injected"]}}) == []


def test_other_warnings_always_shown():
    ws = ("LIMIT 5000 clamped to 1000", "scan estimate unavailable", "LIMIT 1000 injected")
    assert ui.visible_guardrail_warnings(_resp(3, warnings=ws)) == list(ws[:2])
