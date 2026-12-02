"""Analytics page: the "AI Feedback (agent reviews)" section (Phase 13D, task 11).

Static checks read the HTML, JavaScript and CSS files. Behaviour is
tested in a real browser: tests/frontend/ai_feedback_analytics_harness.js
runs the real ai_feedback_analytics.js in headless Chrome (or Edge) with a
fake request function, and renders it with the real analytics.css at a
phone width. Those tests are skipped when no Chromium-based browser is
installed. No server and no database are used.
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
MODULE = FRONTEND / "js" / "ai_feedback_analytics.js"
ANALYTICS_JS = FRONTEND / "js" / "analytics.js"
ANALYTICS_HTML = FRONTEND / "analytics.html"
ANALYTICS_CSS = FRONTEND / "css" / "analytics.css"
HARNESS_JS = Path(__file__).resolve().parent / "frontend" / "ai_feedback_analytics_harness.js"

UNSAFE = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function")


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------


def test_page_loads_the_module_before_the_page_script() -> None:
    page = ANALYTICS_HTML.read_text(encoding="utf-8")
    scripts = re.findall(r'<script src="\./js/([a-z_]+\.js)" defer></script>', page)

    assert scripts == ["common.js", "notifications.js", "ai_feedback_analytics.js", "analytics.js"]


def test_section_is_staff_only_and_hidden_by_default() -> None:
    page = ANALYTICS_HTML.read_text(encoding="utf-8")
    section = re.search(r'<section\s+class="analytics-section d-none"\s+id="ai-feedback"(.*?)</section>', page, re.S)

    assert section, "AI feedback section"
    assert 'data-visible-roles="admin agent"' in section.group(1)
    assert 'aria-labelledby="aiFeedbackSectionHeading"' in section.group(1)
    assert re.search(r'<h3 id="aiFeedbackSectionHeading">\s*AI Feedback \(agent reviews\)\s*</h3>', section.group(1))
    assert '<div id="aiFeedbackAnalytics">' in section.group(1)
    # It follows the benchmark section and is a separate section.
    assert page.index('id="model-performance"') < page.index('id="ai-feedback"')


def test_figures_are_requested_only_after_the_staff_check() -> None:
    source = ANALYTICS_JS.read_text(encoding="utf-8")
    initialise = source[source.index("async function initialiseAnalytics()"):]

    assert initialise.index("if (!isStaff(user))") < initialise.index("loadAiFeedbackAnalytics()")
    assert "window.ResolveAIFeedbackAnalytics.createSection" in source
    assert "checkApiResponse" in source[source.index("async function loadAiFeedbackAnalytics()"):]


@pytest.mark.parametrize("path", [MODULE, ANALYTICS_JS])
def test_no_unsafe_html_apis(path: Path) -> None:
    source = path.read_text(encoding="utf-8")

    for forbidden in UNSAFE:
        assert forbidden not in source, forbidden


def test_module_sets_only_fixed_attributes_and_never_computes_rates() -> None:
    source = MODULE.read_text(encoding="utf-8")

    assert sorted(set(re.findall(r'setAttribute\("([a-z-]+)"', source))) == ["aria-busy", "aria-live", "role"]
    # Percentages come only from the API's value; no division of counts.
    assert "rate.value * 100" not in source
    assert "percent(rate.value)" in source
    assert not re.search(r"numerator\s*/\s*.*denominator", source)
    # Option values are index keys, never response text.
    assert "option.value = key;" in source


def test_module_never_names_accuracy_metrics() -> None:
    # Code and displayed text only (the header comment says these figures
    # are NOT model accuracy).
    lines = MODULE.read_text(encoding="utf-8").splitlines()
    code = "\n".join(line for line in lines if not line.lstrip().startswith("//")).lower()

    for word in ("accuracy", "precision", "recall", "f1"):
        assert word not in code, word


def test_styles_stack_cohorts_and_scroll_wide_tables() -> None:
    css = ANALYTICS_CSS.read_text(encoding="utf-8")

    assert ".ai-feedback-analytics .table-responsive {\n    max-width: 100%;\n    overflow-x: auto;" in css
    assert re.search(
        r"@media \(max-width: 991\.98px\) \{\s*\.ai-feedback-cohorts \{\s*grid-template-columns: minmax\(0, 1fr\);",
        css,
    )


def test_existing_analytics_sections_are_kept() -> None:
    page = ANALYTICS_HTML.read_text(encoding="utf-8")
    source = ANALYTICS_JS.read_text(encoding="utf-8")

    for marker in ('id="analyticsTotalTickets"', 'id="confirmedCategoryChart"', 'id="aiPredictionChart"',
                   'id="model-performance"', 'id="categoryMetricsTableBody"', 'id="confusionMatrixContainer"',
                   'id="benchmarkDisclaimer"', 'id="modelStatus"'):
        assert marker in page, marker

    for loader in ("loadOperationsAnalytics()", "loadModelPerformance()", "loadModelStatus()",
                   "loadAiFeedbackAnalytics()"):
        assert loader in source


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


# Every case in ai_feedback_analytics_harness.js.
BROWSER_CASES = [
    "renders_the_section_with_the_exact_disclaimer",
    "current_cohort_figures",
    "historical_cohort_is_separate_and_has_no_review_rate",
    "rates_are_never_calculated_in_the_browser",
    "zero_denominator_is_not_available",
    "interval_only_when_supplied",
    "category_breakdown",
    "confidence_band_breakdown",
    "model_version_breakdown_keeps_cohorts_apart",
    "prediction_check_table",
    "filters_use_the_api_contract",
    "version_values_are_encoded_and_never_used_as_option_values",
    "stale_responses_never_overwrite_a_newer_filter",
    "loading_state_is_announced",
    "first_load_error_shows_a_safe_message",
    "later_error_keeps_previous_figures",
    "invalid_response_is_handled",
    "empty_cohorts_have_explanations",
    "unexpected_text_renders_literally",
    "loading_the_script_twice_keeps_one_module",
    "phone_layout_has_no_page_overflow",
]


@pytest.fixture(scope="module")
def browser_results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict]:
    browser = find_browser()

    if browser is None:
        pytest.skip("No Chrome or Edge browser is installed for the frontend tests.")

    work = tmp_path_factory.mktemp("ai_feedback_analytics_browser")
    page = work / "harness.html"
    settings = {"MODULE_URL": MODULE.as_uri(), "CSS_URL": ANALYTICS_CSS.as_uri()}
    page.write_text(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>AI feedback analytics harness</title>"
        f"<link rel=\"stylesheet\" href=\"{ANALYTICS_CSS.as_uri()}\"></head><body>"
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
