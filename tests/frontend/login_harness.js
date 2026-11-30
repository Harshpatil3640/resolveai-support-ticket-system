"use strict";

// Browser tests for the sign-in page (frontend/index.html + js/app.js).
//
// Loaded by tests/test_frontend_login.py, which serves this harness, a
// copy of the real index.html (external CDN tags removed, login_fetch.js
// injected first) and the real scripts from a local HTTP server. Each case
// opens the sign-in page in its own iframe, whose fetch is replaced by
// login_fetch.js with the case's canned response (no API, no database),
// fills in the form, submits it, and records what the page did. The
// observations are written as JSON into <pre id="results">; the Python
// test makes the assertions.

(async function () {

    const out = document.getElementById("results");
    const EMAIL = "person@example.test";
    const PASSWORD = "Harness-Secret-Passw0rd!";

    const RATE_LIMITED = {
        status: 429,
        body: { detail: "Too many sign-in attempts. Please try again later." }
    };

    const CASES = {
        success: {
            status: 200,
            body: { access_token: "harness-token-123", token_type: "bearer" }
        },
        wrong_password: {
            status: 401,
            body: { detail: "Incorrect email or password." },
            headers: { "WWW-Authenticate": "Bearer" }
        },
        unknown_account: {
            status: 401,
            body: { detail: "Incorrect email or password." },
            headers: { "WWW-Authenticate": "Bearer" }
        },
        rate_limited_300: { ...RATE_LIMITED, headers: { "Retry-After": "300" } },
        rate_limited_45: { ...RATE_LIMITED, headers: { "Retry-After": "45" } },
        rate_limited_1: { ...RATE_LIMITED, headers: { "Retry-After": "1" } },
        rate_limited_60: { ...RATE_LIMITED, headers: { "Retry-After": "60" } },
        rate_limited_61: { ...RATE_LIMITED, headers: { "Retry-After": "61" } },
        rate_limited_no_header: { ...RATE_LIMITED },
        rate_limited_http_date: {
            ...RATE_LIMITED,
            headers: { "Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT" }
        },
        rate_limited_garbage: {
            ...RATE_LIMITED,
            headers: { "Retry-After": "<script>alert(1)</script>" }
        },
        server_error_html: {
            status: 500,
            raw: "<html><body>Traceback (most recent call last): " +
                "File \"app/main.py\" SECRET</body></html>",
            headers: { "Content-Type": "text/html" }
        },
        network_error: { networkError: true }
    };

    // Read by login_fetch.js inside each iframe.
    window.HARNESS = {
        spec: name => CASES[name],
        requests: {},
        consoleLines: {}
    };

    const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

    function loaded(frame) {
        return new Promise(resolve => {
            frame.addEventListener("load", () => resolve(), { once: true });
        });
    }

    async function runCase(name) {

        const frame = document.createElement("iframe");
        frame.style.width = "1200px";
        frame.style.height = "800px";

        const firstLoad = loaded(frame);
        frame.src = `/login.html#${name}`;
        document.body.appendChild(frame);
        await firstLoad;

        const doc = frame.contentDocument;
        doc.getElementById("emailInput").value = EMAIL;
        doc.getElementById("passwordInput").value = PASSWORD;

        let navigated = false;
        const navigation = loaded(frame).then(() => { navigated = true; });

        doc.getElementById("loginForm").requestSubmit();

        // Wait for an alert or a navigation.
        for (let i = 0; i < 200 && !navigated; i++) {
            const alert = doc.getElementById("loginAlert");
            const button = doc.getElementById("loginButton");

            if (
                alert && !alert.classList.contains("d-none") &&
                button && !button.disabled
            ) {
                break;
            }

            await sleep(25);
        }

        if (CASES[name].status === 200) {
            await Promise.race([navigation, sleep(5000)]);
        }

        const win = frame.contentWindow;
        const current = frame.contentDocument;
        const alert = navigated ? null : current.getElementById("loginAlert");
        const button = navigated ? null : current.getElementById("loginButton");

        const result = {
            name,
            navigated,
            path: win.location.pathname,
            arrived: navigated && !!current.getElementById("arrived"),
            token: win.sessionStorage.getItem("resolveai_access_token"),
            alertText: alert ? alert.textContent : null,
            alertVisible: alert ? !alert.classList.contains("d-none") : false,
            alertIsDanger: alert ? alert.classList.contains("alert-danger") : false,
            alertHtml: alert ? alert.innerHTML : null,
            buttonText: button ? button.textContent.trim() : null,
            buttonDisabled: button ? button.disabled : null,
            passwordValue: navigated ? null :
                current.getElementById("passwordInput").value,
            requests: window.HARNESS.requests[name] || [],
            consoleLines: window.HARNESS.consoleLines[name] || [],
            storage: JSON.stringify({ ...win.sessionStorage, ...win.localStorage })
        };

        win.sessionStorage.clear();
        frame.remove();

        return result;
    }

    const results = [];

    for (const name of Object.keys(CASES)) {
        try {
            results.push(await runCase(name));
        } catch (error) {
            results.push({ name, harnessError: String(error && error.stack || error) });
        }
    }

    out.textContent = JSON.stringify({ email: EMAIL, password: PASSWORD, results });

})();
