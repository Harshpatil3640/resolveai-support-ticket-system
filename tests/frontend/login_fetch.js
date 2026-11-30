"use strict";

// Injected first into the copied sign-in page by tests/test_frontend_login.py.
// Replaces fetch with the canned response of the case named in the URL
// fragment (see login_harness.js), records each request, and records
// anything written to the console.

(function () {

    const harness = window.parent.HARNESS;
    const name = window.location.hash.slice(1);
    const spec = harness.spec(name);

    harness.requests[name] = harness.requests[name] || [];
    harness.consoleLines[name] = harness.consoleLines[name] || [];

    for (const method of ["log", "info", "warn", "error", "debug"]) {
        const original = window.console[method].bind(window.console);

        window.console[method] = (...args) => {
            harness.consoleLines[name].push(
                `${method}: ${args.map(arg => String(arg)).join(" ")}`
            );
            original(...args);
        };
    }

    window.addEventListener("error", event => {
        harness.consoleLines[name].push(`uncaught: ${event.message}`);
    });

    window.fetch = async function (url, options = {}) {

        const headers = new Headers(options.headers || {});

        harness.requests[name].push({
            url: String(url),
            method: options.method || "GET",
            contentType: headers.get("Content-Type"),
            body: options.body === undefined ? null : String(options.body)
        });

        if (spec.networkError) {
            throw new TypeError("Failed to fetch");
        }

        const responseHeaders = new Headers(spec.headers || {});
        let body = spec.raw;

        if (body === undefined) {
            body = JSON.stringify(spec.body);
            responseHeaders.set("Content-Type", "application/json");
        }

        return new Response(body, {
            status: spec.status,
            headers: responseHeaders
        });
    };

})();
