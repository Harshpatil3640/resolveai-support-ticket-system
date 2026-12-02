"use strict";

// Browser tests for frontend/js/ai_feedback_analytics.js (Phase 13D).
//
// Loaded by tests/test_frontend_ai_feedback_analytics.py into a generated
// page. Runs in headless Chrome with a fake request function (no server,
// no database). Each case builds a fresh section. The layout case renders
// it in an iframe 400 px wide with the real analytics.css. Results are
// written as JSON into <pre id="results">.

(async function () {

    const { MODULE_URL, CSS_URL } = window.HARNESS;

    const out = document.getElementById("results");
    const mount = document.getElementById("mount");
    const results = [];

    const DISCLAIMER =
        "These figures describe how agents responded to confident AI suggestions. " +
        "They are not a measure of model accuracy: only suggestions above the " +
        "threshold are reviewed, agents choose which tickets to review and see the " +
        "suggestion before deciding, and final categories are not limited to the " +
        "model's labels.";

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

    const { createSection, MESSAGES } = window.ResolveAIFeedbackAnalytics;

    // -----------------------------------------------------------------
    // Fixtures (shaped like GET /api/analytics/ai-feedback)
    // -----------------------------------------------------------------

    function rate(numerator, denominator, value = null, interval = null) {
        return { numerator, denominator, value, interval };
    }

    function current(overrides = {}) {
        return Object.assign({
            eligible: 40, below_threshold: 10, reviewed: 30, not_reviewed: 10,
            accepted: 24, corrected: 6, corrected_to_model_label: 4, corrected_outside_labels: 2,
            implicit_matches: 3, category_differs_from_review: 1, review_changed: 2,
            review_rate: rate(30, 40, 0.75),
            acceptance_rate: rate(24, 30, 0.8),
            correction_rate: rate(6, 30, 0.2, { low: 0.0951, high: 0.3714 })
        }, overrides);
    }

    function historical(overrides = {}) {
        return Object.assign({
            predictions: 9, reviewed: 3, accepted: 2, corrected: 1,
            corrected_to_model_label: 0, corrected_outside_labels: 1,
            category_differs_from_review: 1, review_changed: 0,
            acceptance_rate: rate(2, 3), correction_rate: rate(1, 3)
        }, overrides);
    }

    function metrics(overrides = {}) {
        return Object.assign({
            total_tickets: 60, no_prediction: 1, total_predictions: 59,
            current: current(),
            historical: historical(),
            prediction_check_breakdown: [
                { status: "matched_current_model", count: 30 },
                { status: "different_current_prediction", count: 0 },
                { status: "model_version_unknown", count: 3 },
                { status: "model_version_different", count: 0 },
                { status: "model_unavailable", count: 0 },
                { status: "check_failed", count: 0 }
            ],
            by_predicted_category: [
                { predicted_category: "REFUND", eligible: 31, reviewed: 30, accepted: 25, corrected: 5,
                  corrected_to_model_label: 4, corrected_outside_labels: 1,
                  review_rate: rate(30, 31, 30 / 31), correction_rate: rate(5, 30, 5 / 30) },
                { predicted_category: "PAYMENT", eligible: 9, reviewed: 0, accepted: 0, corrected: 0,
                  corrected_to_model_label: 0, corrected_outside_labels: 0,
                  review_rate: rate(0, 9), correction_rate: rate(0, 0) }
            ],
            by_confidence_band: [
                { lower: 0.7, upper: 0.8, reviewed: 2, accepted: 1, corrected: 1, correction_rate: rate(1, 2) },
                { lower: 0.9, upper: 1.0, reviewed: 28, accepted: 23, corrected: 5, correction_rate: rate(5, 28) }
            ],
            by_model_version: [
                { model_version: "v1", label: "v1", current: current(), historical: historical({ predictions: 6 }) },
                { model_version: null, label: "Unrecorded (before 13B)",
                  current: current({ eligible: 0, below_threshold: 0, reviewed: 0, not_reviewed: 0, accepted: 0,
                      corrected: 0, corrected_to_model_label: 0, corrected_outside_labels: 0, implicit_matches: 0,
                      category_differs_from_review: 0, review_changed: 0, review_rate: rate(0, 0),
                      acceptance_rate: rate(0, 0), correction_rate: rate(0, 0) }),
                  historical: historical({ predictions: 3 }) }
            ],
            model_version_filter: null,
            unrecorded_version_only: false,
            min_rate_sample: 30,
            disclaimer: DISCLAIMER
        }, overrides);
    }

    function deferred() {
        let resolve;
        let reject;
        const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
        return { deferred: true, promise, resolve, reject };
    }

    function setup(responses = [metrics()]) {
        const calls = [];
        const queue = [...responses];

        const request = url => {
            calls.push(url);
            const next = queue.shift();

            if (next && next.deferred) {
                return next.promise;
            }

            if (next instanceof Error) {
                return Promise.reject(next);
            }

            return Promise.resolve(JSON.parse(JSON.stringify(next)));
        };

        mount.replaceChildren();
        const section = createSection({ request });
        mount.append(section.element);

        return { section, root: section.element, calls };
    }

    function rowsOf(root, selector) {
        return [...root.querySelectorAll(`${selector} tbody tr`)].map(row =>
            [...row.children].map(cell => cell.textContent)
        );
    }

    function measures(root, selector) {
        return Object.fromEntries(rowsOf(root, `${selector} .ai-feedback-measures`).map(([label, value]) => [label, value]));
    }

    function status(root) {
        return root.querySelector(".ai-feedback-analytics-status").textContent;
    }

    function choose(root, text) {
        const select = root.querySelector("#aiFeedbackVersionFilter");
        const option = [...select.options].find(o => o.textContent === text);
        assert(option, `no option ${text}`);
        select.value = option.value;
        select.dispatchEvent(new Event("change"));
    }

    // -----------------------------------------------------------------
    // Cases
    // -----------------------------------------------------------------

    const cases = {

        async renders_the_section_with_the_exact_disclaimer() {
            const { section, root, calls } = setup();

            await section.load();
            await flush();

            equal(calls[0], "/api/analytics/ai-feedback", "no filter");
            equal(root.querySelector(".ai-feedback-disclaimer").textContent, DISCLAIMER, "disclaimer");
            assert(!root.querySelector(".ai-feedback-disclaimer").classList.contains("d-none"), "visible");
            equal(
                root.querySelector(".ai-feedback-totals").textContent,
                "Showing all model versions. Tickets: 60 · with an AI prediction: 59 · without one: 1.",
                "totals"
            );
            assert(!/accuracy|precision|recall|f1/i.test(root.textContent.replace(DISCLAIMER, "")),
                "never called accuracy");
        },

        async current_cohort_figures() {
            const { section, root } = setup();
            await section.load();

            const values = measures(root, ".ai-feedback-current");

            equal(values["Eligible predictions (shown as suggestions)"], "40", "eligible");
            equal(values["Below-threshold predictions"], "10", "below");
            equal(values["Reviewed"], "30", "reviewed");
            equal(values["Not reviewed"], "10", "not reviewed");
            equal(values["Accepted"], "24", "accepted");
            equal(values["Corrected"], "6", "corrected");
            equal(values["Corrected to a model label"], "4", "to label");
            equal(values["Corrected outside the model labels"], "2", "outside");
            equal(values["Implicit matches"], "3" + MESSAGES.implicitNote, "implicit, informational");
            equal(values["Final category differs from the recorded review"], "1", "differs");
            equal(values["Reviews changed"], "2", "changed");
            equal(values["Review rate (reviewed of eligible)"], "30 of 40 (75%)", "review rate");
            equal(values["Acceptance rate (accepted of reviewed)"], "24 of 30 (80%)", "acceptance");
            equal(values["Correction rate (corrected of reviewed)"], "6 of 30 (20%; 95% interval 9.5%–37.1%)", "correction");
        },

        async historical_cohort_is_separate_and_has_no_review_rate() {
            const { section, root } = setup();
            await section.load();

            const values = measures(root, ".ai-feedback-historical");

            equal(values["Historical predictions"], "9", "predictions");
            equal(values["Reviewed"], "3", "reviewed");
            equal(values["Corrected outside the model labels"], "1", "outside");
            assert(!Object.keys(values).some(label => /review rate/i.test(label)), "no review rate");
            equal(values["Acceptance rate (accepted of reviewed)"], "2 of 3 (rate not shown: fewer than 30 reviews)", "small");
            assert(root.querySelector(".ai-feedback-historical").textContent.includes("thresholds were recorded"),
                "explains the missing thresholds");
            assert(root.querySelector(".ai-feedback-current") !== root.querySelector(".ai-feedback-historical"),
                "separate panels");
        },

        async rates_are_never_calculated_in_the_browser() {
            const { section, root } = setup([metrics({
                current: current({
                    reviewed: 29, not_reviewed: 11, accepted: 23,
                    review_rate: rate(29, 40, 0.725),
                    // Values the browser must not compute itself:
                    acceptance_rate: rate(23, 29),
                    correction_rate: rate(6, 29)
                })
            })]);
            await section.load();

            const values = measures(root, ".ai-feedback-current");

            equal(values["Acceptance rate (accepted of reviewed)"], "23 of 29 (rate not shown: fewer than 30 reviews)", "withheld");
            equal(values["Correction rate (corrected of reviewed)"], "6 of 29 (rate not shown: fewer than 30 reviews)", "no interval");
            equal(values["Review rate (reviewed of eligible)"], "29 of 40 (72.5%)", "API value");
        },

        async zero_denominator_is_not_available() {
            const { section, root } = setup([metrics({
                by_predicted_category: [metrics().by_predicted_category[1]]
            })]);
            await section.load();

            const [row] = rowsOf(root, ".ai-feedback-categories");

            equal(row[0], "PAYMENT", "category");
            equal(row[6], "0 of 9 (rate not shown: fewer than 30 eligible predictions)", "review rate");
            equal(row[7], "0 of 0 (not available)", "correction rate");
            assert(!/\(0%/.test(root.querySelector(".ai-feedback-categories").textContent), "no misleading 0%");
        },

        async interval_only_when_supplied() {
            const { section, root } = setup([metrics({
                current: current({ correction_rate: rate(6, 30, 0.2) })
            })]);
            await section.load();

            equal(measures(root, ".ai-feedback-current")["Correction rate (corrected of reviewed)"], "6 of 30 (20%)", "no interval");
        },

        async category_breakdown() {
            const { section, root } = setup();
            await section.load();

            const rows = rowsOf(root, ".ai-feedback-categories");

            equal(JSON.stringify(rows[0]), JSON.stringify([
                "REFUND", "31", "30", "25", "4", "1", "30 of 31 (96.8%)", "5 of 30 (16.7%)"
            ]), "refund row");
            equal(rows.length, 2, "two categories");
            equal(root.querySelector(".ai-feedback-categories thead th").scope, "col", "column headers");
            equal(root.querySelector(".ai-feedback-categories tbody th").scope, "row", "row headers");
        },

        async confidence_band_breakdown() {
            const { section, root } = setup();
            await section.load();

            const rows = rowsOf(root, ".ai-feedback-bands");

            equal(JSON.stringify(rows), JSON.stringify([
                ["70–80%", "2", "1", "1", "1 of 2 (rate not shown: fewer than 30 reviews)"],
                ["90–100% (inclusive)", "28", "23", "5", "5 of 28 (rate not shown: fewer than 30 reviews)"]
            ]), "bands");
        },

        async model_version_breakdown_keeps_cohorts_apart() {
            const { section, root } = setup();
            await section.load();

            const rows = rowsOf(root, ".ai-feedback-versions");

            equal(rows.length, 4, "two rows per version");
            equal(JSON.stringify(rows.map(row => [row[0], row[1]])), JSON.stringify([
                ["v1", "Current"], ["v1", "Historical"],
                ["Unrecorded (before 13B)", "Current"], ["Unrecorded (before 13B)", "Historical"]
            ]), "labels");
            equal(rows[1][6], "Not applicable", "no historical review rate");
            equal(rows[2][6], "0 of 0 (not available)", "empty current");
        },

        async prediction_check_table() {
            const { section, root } = setup();
            await section.load();

            const rows = rowsOf(root, ".ai-feedback-checks");

            equal(rows.length, 6, "six statuses");
            equal(JSON.stringify(rows[0]), JSON.stringify(["Reproduced by the current model", "30"]), "first");
        },

        async filters_use_the_api_contract() {
            const { section, root, calls } = setup([
                metrics(),
                metrics({ model_version_filter: "v1", by_model_version: [metrics().by_model_version[0]] }),
                metrics({ unrecorded_version_only: true, by_model_version: [metrics().by_model_version[1]] }),
                metrics()
            ]);

            await section.load();

            const options = [...root.querySelectorAll("#aiFeedbackVersionFilter option")].map(o => o.textContent);
            equal(JSON.stringify(options), JSON.stringify(["All versions", "v1", "Unrecorded (before 13B)"]), "options");

            choose(root, "v1");
            await flush();
            equal(calls[1], "/api/analytics/ai-feedback?model_version=v1", "version");
            assert(root.querySelector(".ai-feedback-totals").textContent.startsWith("Showing model version v1."), "described");

            choose(root, "Unrecorded (before 13B)");
            await flush();
            equal(calls[2], "/api/analytics/ai-feedback?unrecorded_version=true", "unrecorded");
            assert(root.querySelector(".ai-feedback-totals").textContent.startsWith(MESSAGES.showingUnrecorded), "described");

            choose(root, "All versions");
            await flush();
            equal(calls[3], "/api/analytics/ai-feedback", "all");

            assert(calls.every(url => !(url.includes("model_version=") && url.includes("unrecorded_version="))),
                "never both");
            equal(JSON.stringify([...root.querySelectorAll("#aiFeedbackVersionFilter option")].map(o => o.textContent)),
                JSON.stringify(options), "versions remembered");
        },

        async version_values_are_encoded_and_never_used_as_option_values() {
            const odd = "v1.2_b-3";
            const { section, root, calls } = setup([
                metrics({ by_model_version: [{ ...metrics().by_model_version[0], model_version: odd, label: odd }] }),
                metrics()
            ]);
            await section.load();

            const option = [...root.querySelectorAll("#aiFeedbackVersionFilter option")].find(o => o.textContent === odd);
            assert(option && option.value !== odd && /^version-\d+$/.test(option.value), "index key");

            choose(root, odd);
            await flush();
            equal(calls[1], `/api/analytics/ai-feedback?model_version=${encodeURIComponent(odd)}`, "encoded");
        },

        async stale_responses_never_overwrite_a_newer_filter() {
            const slow = deferred();
            const { section, root } = setup([
                metrics(),
                slow,
                metrics({ unrecorded_version_only: true, total_tickets: 3, no_prediction: 0, total_predictions: 3 })
            ]);
            await section.load();

            choose(root, "v1");
            choose(root, "Unrecorded (before 13B)");
            await flush();

            slow.resolve(metrics({ model_version_filter: "v1", total_tickets: 99 }));
            await flush();

            assert(root.querySelector(".ai-feedback-totals").textContent.startsWith(MESSAGES.showingUnrecorded),
                "newest selection kept");
            assert(!root.textContent.includes("99"), "stale response ignored");
        },

        async loading_state_is_announced() {
            const pending = deferred();
            const { section, root } = setup([pending]);

            const loading = section.load();
            await flush();

            equal(status(root), MESSAGES.loading, "loading text");
            equal(root.querySelector(".ai-feedback-analytics-status").getAttribute("aria-live"), "polite", "live region");
            equal(root.querySelector(".ai-feedback-analytics-content").getAttribute("aria-busy"), "true", "busy");

            pending.resolve(metrics());
            await loading;

            equal(status(root), "", "cleared");
            equal(root.querySelector(".ai-feedback-analytics-content").getAttribute("aria-busy"), "false", "not busy");
        },

        async first_load_error_shows_a_safe_message() {
            const { section, root } = setup([new Error("Traceback: secret detail")]);
            await section.load();

            equal(status(root), MESSAGES.loadFailed, "message");
            assert(!root.textContent.includes("secret"), "no details");
            equal(root.querySelector(".ai-feedback-analytics-content").childElementCount, 0, "no figures");
        },

        async later_error_keeps_previous_figures() {
            const { section, root } = setup([metrics(), new Error("boom")]);
            await section.load();

            choose(root, "v1");
            await flush();

            equal(status(root), MESSAGES.keptPrevious, "explained");
            assert(root.querySelector(".ai-feedback-current"), "figures kept");
        },

        async invalid_response_is_handled() {
            const { section, root } = setup([{ unexpected: true }]);
            await section.load();

            equal(status(root), MESSAGES.invalid, "message");
        },

        async empty_cohorts_have_explanations() {
            const empty = current({
                eligible: 0, below_threshold: 0, reviewed: 0, not_reviewed: 0, accepted: 0, corrected: 0,
                corrected_to_model_label: 0, corrected_outside_labels: 0, implicit_matches: 0,
                category_differs_from_review: 0, review_changed: 0,
                review_rate: rate(0, 0), acceptance_rate: rate(0, 0), correction_rate: rate(0, 0)
            });
            const { section, root } = setup([metrics({
                current: empty,
                historical: historical({ predictions: 0, reviewed: 0, accepted: 0, corrected: 0,
                    corrected_outside_labels: 0, category_differs_from_review: 0,
                    acceptance_rate: rate(0, 0), correction_rate: rate(0, 0) }),
                by_predicted_category: [], by_confidence_band: [], by_model_version: []
            })]);
            await section.load();

            equal(root.querySelector(".ai-feedback-current .analytics-empty-state").textContent,
                "No current-cohort predictions yet. Current-cohort data will appear as new tickets are created with recorded prediction thresholds.",
                "current empty");
            equal(root.querySelector(".ai-feedback-historical .analytics-empty-state").textContent,
                MESSAGES.historicalEmpty, "historical empty");
            assert(root.textContent.includes(MESSAGES.categoryEmpty), "category empty");
            assert(root.textContent.includes(MESSAGES.bandEmpty), "band empty");
            assert(!/\b0%/.test(root.textContent), "no 0% rates");
        },

        async unexpected_text_renders_literally() {
            const payload = "<img src=x onerror=\"window.__xss = 1\">";
            const { section, root } = setup([metrics({
                by_predicted_category: [{ ...metrics().by_predicted_category[0], predicted_category: payload }],
                by_model_version: [{ ...metrics().by_model_version[0], model_version: payload, label: payload }],
                model_version_filter: payload
            })]);
            await section.load();
            await flush();

            equal(root.querySelectorAll("img, script").length, 0, "no elements");
            assert(root.textContent.includes(payload), "literal text");
            equal(window.__xss, undefined, "nothing ran");
            assert([...root.querySelectorAll("option")].every(o => !o.value.includes("<")), "no payload in values");
        },

        async loading_the_script_twice_keeps_one_module() {
            const first = window.ResolveAIFeedbackAnalytics;

            await loadScript(MODULE_URL);

            assert(window.ResolveAIFeedbackAnalytics === first, "same module");
        },

        async phone_layout_has_no_page_overflow() {
            const frame = document.createElement("iframe");
            frame.style.width = "400px";
            frame.style.height = "900px";
            document.body.append(frame);

            const doc = frame.contentDocument;
            doc.open();
            doc.write(
                "<!doctype html><html><head><meta name=\"viewport\" content=\"width=device-width\">" +
                `<link rel="stylesheet" href="${CSS_URL}"></head><body style="margin:0"></body></html>`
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

            const { section, root } = setup();
            await section.load();
            doc.body.append(doc.adoptNode(root));
            await flush();

            const currentBox = root.querySelector(".ai-feedback-current").getBoundingClientRect();
            const historicalBox = root.querySelector(".ai-feedback-historical").getBoundingClientRect();
            const versions = root.querySelector(".ai-feedback-versions").parentElement;

            const result = {
                stacked: historicalBox.top >= currentBox.bottom - 1,
                pageOverflow: doc.documentElement.scrollWidth > 400,
                tableScrolls: versions.scrollWidth > versions.clientWidth &&
                    getComputedStyle(versions).overflowX === "auto"
            };

            frame.remove();

            assert(result.stacked, `cohorts stack: ${JSON.stringify(result)}`);
            assert(!result.pageOverflow, `no page overflow: ${JSON.stringify(result)}`);
            assert(result.tableScrolls, `wide table scrolls inside its container: ${JSON.stringify(result)}`);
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
