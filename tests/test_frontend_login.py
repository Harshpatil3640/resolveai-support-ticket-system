"""Frontend sign-in page (Phase 12): 401 and 429 handling in a real browser.

tests/frontend/login_harness.js runs the real frontend/index.html (a copy
with external CDN tags removed), common.js and app.js in headless Chrome
(or Edge). The files are served by a local, standard-library HTTP server
bound to 127.0.0.1 so every page shares one origin; each case's fetch is
replaced by tests/frontend/login_fetch.js with a canned API response. No
API server and no database are used; resolveai.db is never touched. The
browser tests are skipped when no Chromium-based browser is installed.
"""

import functools
import html
import json
import os
import re
import shutil
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
HARNESS_DIR = Path(__file__).resolve().parent / "frontend"
APP_JS = FRONTEND / "js" / "app.js"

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


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------


def test_login_script_never_writes_to_the_console() -> None:
    assert "console." not in APP_JS.read_text(encoding="utf-8")


def test_login_script_handles_429_without_showing_server_text() -> None:
    text = APP_JS.read_text(encoding="utf-8")
    branch = text.split("response.status === 429", 1)[1].split("}", 1)[0]

    assert "rateLimitMessage(response)" in branch
    assert "getApiErrorMessage" not in branch
    assert 'headers.get("Retry-After")' in text


# ---------------------------------------------------------------------------
# Browser behaviour
# ---------------------------------------------------------------------------


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_args) -> None:  # keep test output clean
        pass


def _login_page_copy() -> str:
    """The real sign-in page, offline, with the fake fetch loaded first."""

    text = (FRONTEND / "index.html").read_text(encoding="utf-8")

    # Remove external (CDN) stylesheets and scripts: the test runs offline.
    text = re.sub(r"<link\b[^>]*href=\"https://[^>]*>", "", text, flags=re.DOTALL)
    text = re.sub(
        r"<script\b[^>]*src=\"https://[^>]*>\s*</script>", "", text, flags=re.DOTALL
    )

    assert "https://" not in re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

    return text.replace("<head>", '<head>\n<script src="/login_fetch.js"></script>', 1)


@pytest.fixture(scope="module")
def browser_run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    browser = _find_browser()

    if browser is None:
        pytest.skip("No Chrome or Edge browser is installed for the frontend tests.")

    site = tmp_path_factory.mktemp("login_site")
    shutil.copytree(FRONTEND / "js", site / "js")
    shutil.copytree(FRONTEND / "css", site / "css")
    shutil.copy(HARNESS_DIR / "login_harness.js", site / "login_harness.js")
    shutil.copy(HARNESS_DIR / "login_fetch.js", site / "login_fetch.js")
    (site / "login.html").write_text(_login_page_copy(), encoding="utf-8")
    (site / "dashboard.html").write_text(
        '<!doctype html><title>Dashboard stub</title><p id="arrived">ok</p>',
        encoding="utf-8",
    )
    (site / "harness.html").write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        "<title>Login harness</title></head><body>"
        '<pre id="results">pending</pre>'
        '<script src="/login_harness.js"></script></body></html>',
        encoding="utf-8",
    )

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        functools.partial(_QuietHandler, directory=str(site)),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        completed = subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                f"--user-data-dir={site / 'profile'}",
                "--virtual-time-budget=60000",
                "--dump-dom",
                f"http://127.0.0.1:{server.server_address[1]}/harness.html",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
    finally:
        server.shutdown()
        server.server_close()

    match = re.search(r'<pre id="results">(.*?)</pre>', completed.stdout, re.DOTALL)

    assert match, f"harness produced no results:\n{completed.stdout[-2000:]}"

    raw = html.unescape(match.group(1))

    assert raw != "pending", "the harness did not finish"

    data = json.loads(raw)
    data["cases"] = {result["name"]: result for result in data["results"]}

    return data


def _case(run: dict, name: str) -> dict:
    result = run["cases"][name]

    assert "harnessError" not in result, result.get("harnessError")

    return result


def _assert_form_restored(result: dict) -> None:
    assert result["navigated"] is False
    assert result["alertVisible"] is True
    assert result["alertIsDanger"] is True
    assert result["buttonText"] == "Sign In"
    assert result["buttonDisabled"] is False
    assert result["token"] is None


def test_harness_ran_every_case(browser_run: dict) -> None:
    assert sorted(browser_run["cases"]) == sorted(
        [
            "success",
            "wrong_password",
            "unknown_account",
            "rate_limited_300",
            "rate_limited_45",
            "rate_limited_1",
            "rate_limited_60",
            "rate_limited_61",
            "rate_limited_no_header",
            "rate_limited_http_date",
            "rate_limited_garbage",
            "server_error_html",
            "network_error",
        ]
    )


def test_login_request_keeps_the_oauth2_form_format(browser_run: dict) -> None:
    [request] = _case(browser_run, "wrong_password")["requests"]

    assert request["url"] == "/api/auth/login"
    assert request["method"] == "POST"
    assert request["contentType"] == "application/x-www-form-urlencoded"
    assert dict(
        pair.split("=", 1) for pair in request["body"].split("&")
    ).keys() == {"username", "password"}


def test_successful_sign_in_stores_the_token_and_opens_the_dashboard(
    browser_run: dict,
) -> None:
    result = _case(browser_run, "success")

    assert result["navigated"] is True
    assert result["arrived"] is True
    assert result["path"] == "/dashboard.html"
    assert result["token"] == "harness-token-123"


@pytest.mark.parametrize("name", ["wrong_password", "unknown_account"])
def test_rejected_credentials_show_the_generic_message(
    browser_run: dict, name: str
) -> None:
    result = _case(browser_run, name)

    _assert_form_restored(result)
    assert result["alertText"] == "Incorrect email or password."


def test_unknown_account_and_wrong_password_look_identical(browser_run: dict) -> None:
    wrong = _case(browser_run, "wrong_password")
    unknown = _case(browser_run, "unknown_account")

    assert wrong["alertText"] == unknown["alertText"]
    assert wrong["alertHtml"] == unknown["alertHtml"]


@pytest.mark.parametrize(
    ("name", "wait"),
    [
        ("rate_limited_300", "5 minutes"),
        ("rate_limited_45", "45 seconds"),
        ("rate_limited_1", "1 second"),
        ("rate_limited_60", "1 minute"),
        ("rate_limited_61", "2 minutes"),
    ],
)
def test_rate_limit_shows_a_friendly_message_with_the_wait(
    browser_run: dict, name: str, wait: str
) -> None:
    result = _case(browser_run, name)

    _assert_form_restored(result)
    assert result["alertText"] == (
        f"Too many sign-in attempts. Please try again in {wait}."
    )


@pytest.mark.parametrize(
    "name",
    ["rate_limited_no_header", "rate_limited_http_date", "rate_limited_garbage"],
)
def test_rate_limit_without_a_usable_retry_after(browser_run: dict, name: str) -> None:
    result = _case(browser_run, name)

    _assert_form_restored(result)
    assert result["alertText"] == (
        "Too many sign-in attempts. Please wait a few minutes before trying again."
    )
    assert "<" not in result["alertHtml"]


def test_server_error_never_shows_a_stack_trace(browser_run: dict) -> None:
    result = _case(browser_run, "server_error_html")

    _assert_form_restored(result)
    assert "Traceback" not in result["alertText"]
    assert "SECRET" not in result["alertText"]
    assert "<" not in result["alertHtml"]


def test_network_error_shows_a_message(browser_run: dict) -> None:
    result = _case(browser_run, "network_error")

    _assert_form_restored(result)
    assert result["alertText"]


def test_credentials_never_reach_the_console_or_storage(browser_run: dict) -> None:
    password = browser_run["password"]
    email = browser_run["email"]

    for result in browser_run["cases"].values():
        lines = "\n".join(result["consoleLines"])

        assert password not in lines
        assert email not in lines
        assert password not in result["storage"]
        assert not [line for line in result["consoleLines"] if line.startswith("uncaught")]
