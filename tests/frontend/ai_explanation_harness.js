"use strict";

// Browser tests for frontend/js/ai_explanation.js (Phase 13C).
//
// Loaded by tests/test_frontend_ai_explanation.py into a generated page.
// Runs in headless Chrome with a fake request function (no server, no
// database). Each case builds a fresh panel. The responsive case renders
// the panel inside iframes of a phone and a desktop width with the real
// tickets.css, so the real media queries apply. Results are written as
// JSON into <pre id="results">.

(async function () {

    const { MODULE_URL, CSS_URL } = window.HARNESS;

    const out = document.getElementById("results");
    const mount = document.getElementById("mount");
    const results = [];

    function loadScript(url) {
        return new Promise((resolve, reject) => {
            const script = document.createElement("script");
            script.src = url;
            script.onload = resolve;
            script.onerror = () => reject(new Error(`could not load ${url}`));
            document.head.append(script);
        });
    }

    async function flush() {
        for (let i = 0; i < 6; i++) {
            await new Promise(resolve => setTimeout(resolve, 0));
        }
    }

    function assert(condition, message) {
        if (!condition) {
            throw new Error(message || "assertion failed");
        }
    }

    function equal(actual, expected, message) {
        if (actual !== expected) {
            throw new Error(`${message || "values differ"}: ${JSON.stringify(actual)} !== ${JSON.stringify(expected)}`);
        }
    }

    await loadScript(MODULE_URL);

    const { createPanel, MESSAGES } = window.ResolveAIExplanation;

    // -----------------------------------------------------------------
    // Fixtures
    // -----------------------------------------------------------------

    const TICKET = { id: 6, version: 3, updated_at: "2026-11-30T10:00:00" };

    function available(overrides = {}) {
        return Object.assign({
            status: "available",
            reason: null,
            message: "server text",
            model_version: "bitext-char-lr-2026.11.16",
            suggestion_status: "suggested",
            min_confidence: 0.7,
            calibrated: false,
            method: "linear-logit-margin-v1",
            top_candidate: { category: "REFUND", score: 0.952941 },
            compared_with: { category: "ORDER", score: 0.013070 },
            margin: 4.2892,
            feature_evidence_total: 4.4995,
            baseline_term: -0.2103,
            lead_mainly_from: "ticket_terms",
            no_recognised_terms: false,
            supporting_terms: [
                { term: "refund", contribution: 4.6631, occurrences: 2 },
                { term: "received", contribution: 0.7094, occurrences: 1 },
                { term: "for", contribution: 0.3449, occurrences: 1 },
                { term: "my", contribution: 0.1649, occurrences: 1 },
                { term: "and", contribution: 0.1510, occurrences: 1 }
            ],
            opposing_terms: [
                { term: "order.", contribution: -1.5332, occurrences: 1 },
                { term: "shoes", contribution: -0.2065, occurrences: 1 },
                { term: "not", contribution: -0.0233, occurrences: 1 }
            ],
            supporting_total: 6.2798,
            opposing_total: -1.7803,
            supporting_term_count: 9,
            opposing_term_count: 3,
            input_truncated: false
        }, overrides);
    }

    function unavailable(reason) {
        return {
            status: "unavailable",
            reason,
            message: "server text",
            model_version: null,
            suggestion_status: "unavailable",
            min_confidence: 0.7,
            calibrated: false,
            method: "linear-logit-margin-v1",
            supporting_terms: [],
            opposing_terms: []
        };
    }

    // A panel whose request() returns queued responses (or deferreds).
    function setup(responses = [available()]) {
        const calls = [];
        const queue = [...responses];

        const request = url => {
            calls.push(url);
            const next = queue.length > 1 ? queue.shift() : queue[0];

            if (next && next.deferred) {
                return next.promise;
            }

            if (next instanceof Error) {
                return Promise.reject(next);
            }

            return Promise.resolve(JSON.parse(JSON.stringify(next)));
        };

        mount.replaceChildren();
        const panel = createPanel({ request });
        mount.append(panel.element);
        panel.setTicket(TICKET);

        return { panel, calls, details: panel.element, body: panel.element.querySelector(".ai-explanation-body") };
    }

    function deferred() {
        let resolve;
        let reject;
        const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
        return { deferred: true, promise, resolve, reject };
    }

    async function open(details) {
        details.open = true;
        await flush();
    }

    async function close(details) {
        details.open = false;
        await flush();
    }

    function texts(root, selector) {
        return [...root.querySelectorAll(selector)].map(node => node.textContent);
    }

    // -----------------------------------------------------------------
    // Cases
    // -----------------------------------------------------------------

    const cases = {

        async collapsed_by_default_without_a_request() {
            const { details, calls, body } = setup();

            equal(details.tagName, "DETAILS", "native disclosure");
            equal(details.open, false, "collapsed");
            equal(details.querySelector("summary").textContent, "Why this suggestion?", "toggle text");
            equal(calls.length, 0, "no request before opening");
            equal(body.childElementCount, 0, "empty");
        },

        async opening_loads_lazily_with_a_loading_state() {
            const pending = deferred();
            const { details, calls, body } = setup([pending]);

            await open(details);

            equal(calls.length, 1, "one request");
            equal(calls[0], "/api/tickets/6/ai-explanation", "URL");
            equal(body.textContent, MESSAGES.loading, "loading text");
            equal(body.getAttribute("aria-busy"), "true", "busy");

            pending.resolve(available());
            await flush();

            equal(body.getAttribute("aria-busy"), "false", "not busy");
            assert(body.querySelector(".ai-explanation-headline"), "rendered");
        },

        async renders_a_suggestion_explanation() {
            const { details, body } = setup();

            await open(details);

            equal(body.querySelector(".ai-explanation-headline").textContent, "AI suggestion: REFUND", "headline");
            equal(
                body.querySelector(".ai-explanation-meta").textContent,
                "Model score 95.3% · Threshold 70% (uncalibrated)",
                "meta"
            );
            equal(
                body.querySelector(".ai-explanation-compared").textContent,
                "Compared with next candidate: ORDER (1.3%)",
                "compared"
            );
            equal(body.querySelector(".ai-explanation-heading").textContent, "Terms in this ticket", "heading");
            equal(
                texts(body, ".ai-explanation-column-heading").join("|"),
                "Supporting REFUND|Favouring ORDER",
                "column headings"
            );

            const supporting = body.querySelector('[data-side="supporting"]');
            const opposing = body.querySelector('[data-side="opposing"]');

            equal(texts(supporting, ".ai-term").join(","), "refund,received,for,my,and", "supporting terms");
            equal(texts(opposing, ".ai-term").join(","), "order.,shoes,not", "opposing terms");
            equal(texts(supporting, ".ai-term-value")[0], "+4.66", "signed value");
            equal(texts(opposing, ".ai-term-value")[0], "−1.53", "negative value");
            equal(
                supporting.querySelector(".ai-explanation-total").textContent,
                "Total +6.28 across 9 terms (4 not shown)",
                "full total incl. hidden terms"
            );
            equal(
                opposing.querySelector(".ai-explanation-total").textContent,
                "Total −1.78 across 3 terms",
                "opposing total"
            );
            equal(
                body.querySelector(".ai-explanation-baseline").textContent,
                "Model baseline: −0.21 (favours ORDER)",
                "baseline"
            );
            equal(body.querySelector(".ai-explanation-disclaimer").textContent, MESSAGES.disclaimer, "disclaimer");
            equal(
                MESSAGES.disclaimer,
                "These terms explain the model's ranking, not whether its prediction is correct.",
                "disclaimer wording"
            );
            assert(!body.textContent.includes("baseline, not from terms"), "no baseline note");
            assert(!body.textContent.includes("2,000"), "no truncation note");
        },

        async bar_widths_use_absolute_contributions() {
            const { details, body } = setup();

            await open(details);

            const bars = [...body.querySelectorAll(".ai-term-bar")].map(bar => parseFloat(bar.style.width));

            equal(bars[0], 100, "largest is full width");
            equal(bars[5], parseFloat((1.5332 / 4.6631 * 100).toFixed(1)), "opposing bar by magnitude");
            assert(bars.every(width => width >= 2 && width <= 100), "bounded");
            equal(body.querySelector(".ai-term-bar-track").getAttribute("aria-hidden"), "true", "decorative");
        },

        async abstention_names_the_top_candidate_and_the_baseline() {
            const { details, body } = setup([available({
                suggestion_status: "no_confident_suggestion",
                top_candidate: { category: "ACCOUNT", score: 0.470523 },
                compared_with: { category: "INVOICE", score: 0.1089 },
                baseline_term: 1.3346,
                feature_evidence_total: 0.1286,
                lead_mainly_from: "model_baseline"
            })]);

            await open(details);

            equal(
                body.querySelector(".ai-explanation-headline").textContent,
                "No confident AI suggestion. Top candidate: ACCOUNT (not suggested).",
                "headline"
            );
            assert(body.querySelector(".ai-explanation-meta").textContent.startsWith("Model score 47.1%"), "score");
            assert(body.querySelector(".ai-explanation-meta").textContent.includes("Threshold 70%"), "threshold");
            equal(
                body.querySelector(".ai-explanation-baseline").textContent,
                "Model baseline: +1.33 (favours ACCOUNT)",
                "baseline favours top"
            );
            assert(
                body.textContent.includes(
                    "Most of ACCOUNT's lead over INVOICE comes from the model baseline, not from terms in this ticket."
                ),
                "baseline note"
            );
        },

        async no_recognised_terms_message() {
            const { details, body } = setup([available({
                no_recognised_terms: true,
                supporting_terms: [],
                opposing_terms: [],
                supporting_total: 0,
                opposing_total: 0,
                supporting_term_count: 0,
                opposing_term_count: 0,
                feature_evidence_total: 0,
                baseline_term: 0.4,
                lead_mainly_from: "model_baseline"
            })]);

            await open(details);

            assert(body.textContent.includes(MESSAGES.noTerms), "message");
            equal(
                MESSAGES.noTerms,
                "No recognised model terms were found in this ticket. The result is based on the model baseline.",
                "wording"
            );
            equal(body.querySelectorAll(".ai-term").length, 0, "no term list");
            assert(!body.textContent.includes("Terms in this ticket"), "no terms heading");
        },

        async truncation_note() {
            const { details, body } = setup([available({ input_truncated: true })]);

            await open(details);

            assert(body.textContent.includes("Explanation uses the first 2,000 characters of the ticket text."), "note");
        },

        async unavailable_states_use_fixed_messages() {
            const expected = {
                prediction_mismatch: "Explanation unavailable: stored prediction cannot be verified " +
                    "against the current model and ticket text.",
                model_unavailable: "AI explanation is currently unavailable.",
                unsupported_model: "AI explanation is currently unavailable.",
                explanation_failed: "AI explanation is currently unavailable.",
                no_prediction: MESSAGES.no_prediction,
                invalid_input: MESSAGES.invalid_input,
                some_future_reason: "AI explanation is currently unavailable."
            };

            for (const [reason, text] of Object.entries(expected)) {
                const { details, body } = setup([unavailable(reason)]);

                await open(details);

                equal(body.textContent, text, reason);
                equal(body.querySelectorAll(".ai-term").length, 0, `${reason}: no terms`);
            }
        },

        async server_message_text_is_not_rendered() {
            const response = unavailable("prediction_mismatch");
            response.message = "<b>server says</b>";
            const { details, body } = setup([response]);

            await open(details);

            assert(!body.textContent.includes("server says"), "fixed client text only");
        },

        async repeated_toggle_does_not_refetch() {
            const pending = deferred();
            const { details, calls } = setup([pending]);

            await open(details);
            await close(details);
            await open(details);

            equal(calls.length, 1, "no duplicate while in flight");

            pending.resolve(available());
            await flush();
            await close(details);
            await open(details);
            await close(details);
            await open(details);

            equal(calls.length, 1, "cached while the modal stays open");
        },

        async error_offers_retry_and_retry_refetches() {
            const { details, body, calls } = setup([new Error("network"), available()]);

            await open(details);

            equal(body.querySelector(".ai-explanation-error").textContent, MESSAGES.loadFailed, "error text");
            assert(!body.textContent.includes("network"), "no raw error text");

            body.querySelector(".ai-explanation-retry").click();
            await flush();

            equal(calls.length, 2, "retried");
            assert(body.querySelector(".ai-explanation-headline"), "rendered after retry");
        },

        async error_then_reopen_retries() {
            const { details, calls } = setup([new Error("network"), available()]);

            await open(details);
            await close(details);
            await open(details);

            equal(calls.length, 2, "an error is not cached");
        },

        async invalid_response_is_handled_safely() {
            for (const bad of [null, "text", { status: "available" }, { status: "weird" },
                available({ supporting_terms: [{ term: 5, contribution: 1, occurrences: 1 }] }),
                available({ top_candidate: { category: "REFUND", score: "high" } })]) {
                const { details, body } = setup([bad]);

                await open(details);

                equal(body.textContent, MESSAGES.invalid, JSON.stringify(bad));
            }
        },

        async html_in_terms_renders_as_text() {
            window.__xss = false;
            const payload = "<img src=x onerror=\"window.__xss=true\">";
            const { details, body } = setup([available({
                supporting_terms: [{ term: payload, contribution: 1.5, occurrences: 1 }],
                opposing_terms: [{ term: "<script>window.__xss=true</script>", contribution: -0.5, occurrences: 1 }],
                top_candidate: { category: "<b>REFUND</b>", score: 0.9 }
            })]);

            await open(details);
            await flush();

            equal(body.querySelectorAll("img, script, b").length, 0, "no elements from data");
            equal(body.querySelector(".ai-term").textContent, payload, "shown literally");
            equal(window.__xss, false, "no script ran");

            for (const node of body.querySelectorAll("*")) {
                for (const attribute of node.attributes) {
                    assert(!attribute.value.includes("img") && !attribute.value.includes("script"),
                        `no data in attribute ${attribute.name}`);
                }
            }
        },

        async final_category_and_ticket_are_never_changed() {
            const category = document.getElementById("detailCategory");
            category.textContent = "Technical issue";

            const { details, calls } = setup();

            await open(details);

            equal(category.textContent, "Technical issue", "human category unchanged");
            assert(calls.every(url => url.endsWith("/ai-explanation")), "only explanation reads");
        },

        async new_ticket_version_resets_the_panel() {
            const { panel, details, body, calls } = setup([available(), available({
                top_candidate: { category: "PAYMENT", score: 0.8 }
            })]);

            await open(details);
            equal(calls.length, 1, "loaded");

            panel.setTicket(TICKET);
            equal(details.open, true, "same version keeps the panel");

            panel.setTicket({ ...TICKET, version: 4, updated_at: "2026-11-30T11:00:00" });
            equal(details.open, false, "collapsed on change");
            equal(body.childElementCount, 0, "cleared");

            await open(details);

            equal(calls.length, 2, "refetched for the new version");
            equal(body.querySelector(".ai-explanation-headline").textContent, "AI suggestion: PAYMENT", "new content");
        },

        async mismatch_after_edit_leaves_no_stale_terms() {
            const { panel, details, body } = setup([available(), unavailable("prediction_mismatch")]);

            await open(details);
            assert(body.querySelectorAll(".ai-term").length > 0, "terms before the edit");

            panel.setTicket({ ...TICKET, version: 4, updated_at: "2026-11-30T11:00:00" });
            await open(details);

            equal(body.textContent, MESSAGES.prediction_mismatch, "only the mismatch message");
            equal(body.querySelectorAll(".ai-term, .ai-term-value, .ai-explanation-columns").length, 0, "no stale terms");
            assert(!body.textContent.includes("changed"), "does not claim the text changed");
        },

        async stale_response_after_ticket_change_is_ignored() {
            const slow = deferred();
            const { panel, details, body } = setup([slow, available({
                top_candidate: { category: "PAYMENT", score: 0.8 }
            })]);

            await open(details);

            panel.setTicket({ id: 7, version: 1, updated_at: "x" });
            await open(details);

            slow.resolve(available());
            await flush();

            equal(body.querySelector(".ai-explanation-headline").textContent, "AI suggestion: PAYMENT", "latest wins");
        },

        async reset_panel_never_requests() {
            const { panel, details, calls, body } = setup();

            panel.setTicket(null);
            await open(details);

            equal(calls.length, 0, "no ticket, no request");
            equal(body.childElementCount, 0, "empty");
        },

        async loading_the_script_twice_keeps_one_module() {
            const first = window.ResolveAIExplanation;

            await loadScript(MODULE_URL);

            assert(window.ResolveAIExplanation === first, "same module");
        },

        async columns_stack_on_mobile_and_sit_side_by_side_on_desktop() {
            const layout = {};

            for (const width of [360, 1024]) {
                const frame = document.createElement("iframe");
                frame.style.width = `${width}px`;
                frame.style.height = "900px";
                document.body.append(frame);

                const doc = frame.contentDocument;
                doc.open();
                doc.write(
                    "<!doctype html><html><head><meta name=\"viewport\" content=\"width=device-width\">" +
                    `<link rel="stylesheet" href="${CSS_URL}"></head><body></body></html>`
                );
                doc.close();

                await new Promise(resolve => {
                    const link = doc.querySelector("link");
                    if (link.sheet) {
                        resolve();
                    } else {
                        link.addEventListener("load", resolve);
                        link.addEventListener("error", resolve);
                    }
                });

                const { details } = setup();
                await open(details);
                doc.body.append(doc.adoptNode(details));
                await flush();

                const supporting = details.querySelector('[data-side="supporting"]').getBoundingClientRect();
                const opposing = details.querySelector('[data-side="opposing"]').getBoundingClientRect();

                layout[width] = {
                    stacked: opposing.top >= supporting.bottom - 1,
                    sideBySide: Math.abs(opposing.top - supporting.top) < 1 && opposing.left > supporting.left,
                    overflow: doc.documentElement.scrollWidth > width
                };

                frame.remove();
            }

            assert(layout[360].stacked, `phone stacks: ${JSON.stringify(layout)}`);
            assert(layout[1024].sideBySide, `desktop side by side: ${JSON.stringify(layout)}`);
            assert(!layout[360].overflow, "no horizontal scroll on a phone");
        }
    };

    for (const [name, run] of Object.entries(cases)) {
        try {
            await run();
            results.push({ name, ok: true });
        } catch (error) {
            results.push({ name, ok: false, error: String(error && error.message || error) });
        }
    }

    out.textContent = JSON.stringify(results);
    document.title = "done";

}());
