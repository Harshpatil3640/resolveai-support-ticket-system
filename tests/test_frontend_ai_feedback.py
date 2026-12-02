"""Frontend AI review panel (Phase 13D, task 10).

Static checks read the HTML, JavaScript and CSS files. Behaviour is
tested in a real browser: tests/frontend/ai_feedback_harness.js runs the
real ai_feedback.js in headless Chrome (or Edge) with fake request,
confirm and callback functions, and renders it with the real tickets.css
at a phone width. Those tests are skipped when no Chromium-based browser
is installed. No server and no database are used.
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
MODULE = FRONTEND / "js" / "ai_feedback.js"
TICKETS_JS = FRONTEND / "js" / "tickets.js"
TICKETS_HTML = FRONTEND / "tickets.html"
TICKETS_CSS = FRONTEND / "css" / "tickets.css"
HARNESS_JS = Path(__file__).resolve().parent / "frontend" / "ai_feedback_harness.js"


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


def test_module_sets_only_fixed_attributes() -> None:
    source = MODULE.read_text(encoding="utf-8")

    assert sorted(set(re.findall(r'setAttribute\("([a-z-]+)"', source))) == [
        "aria-busy", "aria-labelledby", "aria-live", "list", "role",
    ]
    # Option values come from the fixed label list only.
    assert "option.value = value;" in source
    assert "MODEL_LABELS.forEach(value =>" in source


def test_module_lists_the_eleven_model_labels() -> None:
    source = MODULE.read_text(encoding="utf-8")
    labels = re.search(r"MODEL_LABELS = Object\.freeze\(\[(.*?)\]\)", source, re.DOTALL).group(1)

    assert re.findall(r'"([A-Z]+)"', labels) == [
        "ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE",
        "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION",
    ]


def test_tickets_page_wires_the_panel_for_staff_with_manage_permission() -> None:
    source = TICKETS_JS.read_text(encoding="utf-8")

    assert '<div class="col-12 d-none" id="detailAiFeedbackGroup"></div>' in source
    assert "window.ResolveAIFeedback.createPanel" in source
    assert "isStaff(currentUser) && aiFeedbackPanel && ticket.ai_eligibility" in source
    assert "{ canManage: showFeedback && canEditTicket(ticket) }" in source
    # Reset whenever the modal closes, like the explanation panel.
    assert "aiExplanationPanel?.setTicket(null);\n            aiFeedbackPanel?.setTicket(null);" in source
    # 409: the existing reload; success: the returned ticket is shown.
    assert "onConflict: reloadActiveTicket" in source
    assert "onUpdated: applyAiFeedbackUpdate" in source
    # Requests only through the panel.
    assert "ai-feedback" not in source.replace("detailAiFeedbackGroup", "")


def test_review_panel_sits_before_the_explanation_panel() -> None:
    source = TICKETS_JS.read_text(encoding="utf-8")

    assert source.index('id="detailAiFeedbackGroup"') < source.index('id="detailAiExplanationGroup"')


def test_review_styles_wrap_on_small_screens() -> None:
    css = TICKETS_CSS.read_text(encoding="utf-8")

    assert ".ai-feedback {" in css
    assert re.search(
        r"@media \(max-width: 575\.98px\) \{\s*\.ai-feedback-actions \.btn \{\s*flex: 1 1 100%;",
        css,
    )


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


def find_browser() -> str | None:
    for candidate in BROWSER_CANDIDATES:
        if candidate and Path(candidate).is_file():
            return candidate

    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)

        if found:
            return found

    return None


# Every case in ai_feedback_harness.js.
BROWSER_CASES = [
    "no_prediction_has_nothing_to_review",
    "below_threshold_has_no_buttons",
    "suggested_manager_sees_accept_and_correct",
    "historical_currently_suggested_has_buttons",
    "historical_not_currently_suggested_has_no_buttons",
    "other_staff_see_status_without_controls",
    "manager_without_review_and_other_staff_without_review",
    "accept_posts_the_decision_and_version",
    "accept_over_a_different_category_asks_first",
    "accept_over_the_same_category_does_not_ask",
    "correction_to_a_model_label",
    "correction_to_free_text_keeps_the_text",
    "empty_correction_is_refused_locally",
    "cancel_closes_the_correction_form",
    "change_review_posts_a_new_review",
    "success_then_refresh_shows_the_new_review",
    "stale_version_409_explains_and_reloads",
    "not_reviewable_409_uses_its_own_message",
    "errors_422_403_503_and_network",
    "authentication_errors_are_left_to_the_page",
    "double_click_sends_one_request",
    "review_count_and_reviewer",
    "category_difference_wording_is_exact",
    "every_prediction_check_message",
    "html_is_rendered_as_text",
    "switching_tickets_resets_everything",
    "closing_the_modal_clears_the_panel",
    "module_never_requests_without_a_click",
    "loading_the_script_twice_keeps_one_module",
    "phone_layout_stacks_buttons_without_overflow",
]


@pytest.fixture(scope="module")
def browser_results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    browser = find_browser()

    if browser is None:
        pytest.skip("No Chrome or Edge browser is installed for the frontend tests.")

    work = tmp_path_factory.mktemp("ai_feedback_browser")
    page = work / "harness.html"
    settings = {"MODULE_URL": MODULE.as_uri(), "CSS_URL": TICKETS_CSS.as_uri()}
    page.write_text(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>AI review harness</title>"
        f"<link rel=\"stylesheet\" href=\"{TICKETS_CSS.as_uri()}\"></head><body>"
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
