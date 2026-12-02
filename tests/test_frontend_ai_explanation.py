"""Frontend "Why this suggestion?" panel (Phase 13C).

Static checks read the HTML, JavaScript and CSS files. Behaviour is
tested in a real browser: tests/frontend/ai_explanation_harness.js runs
the real ai_explanation.js in headless Chrome (or Edge) with a fake
request function, and renders it with the real tickets.css at a phone
and a desktop width. Those tests are skipped when no Chromium-based
browser is installed. No server and no database are used.
"""

import html
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
MODULE = FRONTEND / "js" / "ai_explanation.js"
TICKETS_JS = FRONTEND / "js" / "tickets.js"
TICKETS_HTML = FRONTEND / "tickets.html"
TICKETS_CSS = FRONTEND / "css" / "tickets.css"
HARNESS_JS = Path(__file__).resolve().parent / "frontend" / "ai_explanation_harness.js"


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------


def test_tickets_page_loads_the_module_before_the_page_script() -> None:
    page = TICKETS_HTML.read_text(encoding="utf-8")
    scripts = re.findall(r'<script src="\./js/([a-z_]+\.js)" defer></script>', page)

    assert scripts == ["common.js", "notifications.js", "ai_explanation.js", "ai_feedback.js", "tickets.js"]


def test_module_never_parses_html() -> None:
    source = MODULE.read_text(encoding="utf-8")

    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert forbidden not in source, forbidden

    assert "textContent" in source


def test_module_sets_no_attribute_from_response_data() -> None:
    source = MODULE.read_text(encoding="utf-8")

    # Only fixed attributes are set; terms go through textContent only.
    assert re.findall(r'setAttribute\("([a-z-]+)"', source) == ["aria-hidden", "aria-live", "aria-busy"]
    assert "dataset.side = side" in source


def test_mismatch_message_matches_the_api_and_does_not_claim_an_edit() -> None:
    from app.api.routes.tickets import AI_EXPLANATION_MESSAGES
    from app.ml.explainer import ExplanationReason

    # Join the module's "..." + "..." string continuations.
    source = re.sub(r'"\s*\+\s*"', "", MODULE.read_text(encoding="utf-8"))
    message = AI_EXPLANATION_MESSAGES[ExplanationReason.PREDICTION_MISMATCH]

    assert message == (
        "Explanation unavailable: stored prediction cannot be verified "
        "against the current model and ticket text."
    )
    assert f'prediction_mismatch: "{message}"' in source
    assert "text changed since prediction" not in source


def test_tickets_page_shows_the_panel_to_staff_with_a_suggestion_only() -> None:
    source = TICKETS_JS.read_text(encoding="utf-8")

    assert "showAi && isStaff(currentUser) && aiExplanationPanel" in source
    assert 'getModalElement("detailAiExplanationGroup")\n        ?.classList.toggle("d-none", !showExplanation);' in source
    assert "aiExplanationPanel?.setTicket(showExplanation ? ticket : null);" in source
    # Reset whenever the modal closes.
    assert "aiExplanationPanel?.setTicket(null);" in source
    # Hidden until a staff ticket is shown.
    assert '<div class="col-12 d-none" id="detailAiExplanationGroup"></div>' in source


def test_tickets_page_requests_explanations_only_through_the_panel() -> None:
    source = TICKETS_JS.read_text(encoding="utf-8")

    assert "ai-explanation" not in source.replace("detailAiExplanationGroup", "")
    assert "window.ResolveAIExplanation.createPanel" in source


def test_explanation_styles_stack_on_small_screens() -> None:
    css = TICKETS_CSS.read_text(encoding="utf-8")

    assert ".ai-explanation-columns {\n    display: grid;\n    grid-template-columns: minmax(0, 1fr);" in css
    assert re.search(
        r"@media \(min-width: 768px\) \{\s*\.ai-explanation-columns \{\s*"
        r"grid-template-columns: repeat\(2, minmax\(0, 1fr\)\);",
        css,
    )
    assert "overflow-wrap: anywhere;" in css


# ---------------------------------------------------------------------------
# Behaviour in a real browser
# ---------------------------------------------------------------------------


BROWSER_CANDIDATES = [
    os.environ.get("RESOLVEAI_TEST_BROWSER", ""),
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


def _find_browser() -> str | None:
    for candidate in BROWSER_CANDIDATES:
        if candidate and Path(candidate).is_file():
            return candidate

    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)

        if found:
            return found

    return None


# Every case in ai_explanation_harness.js.
BROWSER_CASES = [
    "collapsed_by_default_without_a_request",
    "opening_loads_lazily_with_a_loading_state",
    "renders_a_suggestion_explanation",
    "bar_widths_use_absolute_contributions",
    "abstention_names_the_top_candidate_and_the_baseline",
    "no_recognised_terms_message",
    "truncation_note",
    "unavailable_states_use_fixed_messages",
    "server_message_text_is_not_rendered",
    "repeated_toggle_does_not_refetch",
    "error_offers_retry_and_retry_refetches",
    "error_then_reopen_retries",
    "invalid_response_is_handled_safely",
    "html_in_terms_renders_as_text",
    "final_category_and_ticket_are_never_changed",
    "new_ticket_version_resets_the_panel",
    "mismatch_after_edit_leaves_no_stale_terms",
    "stale_response_after_ticket_change_is_ignored",
    "reset_panel_never_requests",
    "loading_the_script_twice_keeps_one_module",
    "columns_stack_on_mobile_and_sit_side_by_side_on_desktop",
]


@pytest.fixture(scope="module")
def browser_results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    browser = _find_browser()

    if browser is None:
        pytest.skip("No Chrome or Edge browser is installed for the frontend tests.")

    work = tmp_path_factory.mktemp("ai_explanation_browser")
    page = work / "harness.html"
    settings = {"MODULE_URL": MODULE.as_uri(), "CSS_URL": TICKETS_CSS.as_uri()}
    page.write_text(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>AI explanation harness</title>"
        f"<link rel=\"stylesheet\" href=\"{TICKETS_CSS.as_uri()}\"></head><body>"
        "<p id=\"detailCategory\"></p>"
        "<div id=\"mount\"></div>"
        "<pre id=\"results\">pending</pre>"
        f"<script>window.HARNESS = {json.dumps(settings)};</script>"
        f"<script src=\"{HARNESS_JS.as_uri()}\"></script>"
        "</body></html>",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--allow-file-access-from-files",
            f"--user-data-dir={work / 'profile'}",
            "--virtual-time-budget=60000",
            "--dump-dom",
            page.as_uri(),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )

    match = re.search(r'<pre id="results">(.*?)</pre>', completed.stdout, re.DOTALL)

    assert match, f"harness produced no results:\n{completed.stdout[-2000:]}"

    raw = html.unescape(match.group(1))

    assert raw != "pending", "the harness did not finish"

    return {result["name"]: result for result in json.loads(raw)}


def test_browser_harness_runs_every_case(browser_results: dict[str, dict]) -> None:
    assert sorted(browser_results) == sorted(BROWSER_CASES)


@pytest.mark.parametrize("case", BROWSER_CASES)
def test_browser_behaviour(browser_results: dict[str, dict], case: str) -> None:
    result = browser_results[case]

    assert result["ok"], result.get("error")
