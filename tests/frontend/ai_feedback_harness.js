"use strict";

// Browser tests for frontend/js/ai_feedback.js (Phase 13D).
//
// Loaded by tests/test_frontend_ai_feedback.py into a generated page.
// Runs in headless Chrome with fake request/confirm/onUpdated/onConflict
// functions (no server, no database). Each case builds a fresh panel. The
// layout case renders the panel in an iframe 400 px wide with the real
// tickets.css. Results are written as JSON into <pre id="results">.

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

    const { createPanel, MESSAGES, CHECK_MESSAGES, MODEL_LABELS } = window.ResolveAIFeedback;

    // -----------------------------------------------------------------
    // Fixtures
    // -----------------------------------------------------------------

    function ticket(overrides = {}) {
        return Object.assign({
            id: 6,
            version: 3,
            updated_at: "2026-12-01T10:00:00",
            category: null,
            predicted_category: "REFUND",
            ai_eligibility: "suggested",
            ai_suggestion: { status: "suggested", category: "REFUND" },
            ai_feedback: null
        }, overrides);
    }

    function feedback(overrides = {}) {
        return Object.assign({
            decision: "accepted",
            resulting_category: "REFUND",
            corrected_category: null,
            reviewer: { id: 7, name: "Alex Morgan" },
            reviewed_at: "2026-12-01T10:05:00Z",
            review_count: 1,
            prediction_check: "matched_current_model",
            category_differs_from_review: false
        }, overrides);
    }

    function apiError(status, message = "server detail", kind = "api") {
        const error = new Error(message);
        error.status = status;
        error.kind = kind;
        return error;
    }

    function deferred() {
        let resolve;
        let reject;
        const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
        return { deferred: true, promise, resolve, reject };
    }

    // A panel with recording fakes. ``responses`` are returned in order
    // (an Error rejects; a deferred is returned as its promise).
    function setup({ responses = [], confirmAnswer = true, current = ticket(), canManage = true } = {}) {
        const calls = [];
        const confirms = [];
        const updates = [];
        const conflicts = [];
        const queue = [...responses];

        const request = (url, options) => {
            calls.push({ url, options, body: JSON.parse(options.body) });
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

        const panel = createPanel({
            request,
            confirm: message => {
                confirms.push(message);
                return confirmAnswer;
            },
            formatDate: value => `D(${value})`,
            onUpdated: updated => updates.push(updated),
            onConflict: () => conflicts.push(true)
        });

        mount.append(panel.element);
        panel.setTicket(current, { canManage });

        return { panel, root: panel.element, calls, confirms, updates, conflicts };
    }

    function find(root, selector) {
        return root.querySelector(selector);
    }

    function click(root, selector) {
        const target = find(root, selector);
        assert(target, `no ${selector}`);
        target.click();
    }

    function notice(root) {
        return find(root, ".ai-feedback-notice").textContent;
    }

    function hasButtons(root) {
        return Boolean(find(root, ".ai-feedback-accept") || find(root, ".ai-feedback-correct"));
    }

    async function correctWith(root, text) {
        click(root, ".ai-feedback-correct");
        find(root, ".ai-feedback-input").value = text;
        find(root, ".ai-feedback-form").requestSubmit();
        await flush();
    }

    // -----------------------------------------------------------------
    // Cases
    // -----------------------------------------------------------------

    const cases = {

        async no_prediction_has_nothing_to_review() {
            const { root } = setup({ current: ticket({
                ai_eligibility: "no_prediction",
                predicted_category: null,
                ai_suggestion: { status: "unavailable", category: null }
            }) });

            assert(!hasButtons(root), "no buttons");
            equal(find(root, ".ai-feedback-status").textContent, MESSAGES.nothingToReview, "status");
        },

        async below_threshold_has_no_buttons() {
            const { root } = setup({ current: ticket({
                ai_eligibility: "below_threshold",
                ai_suggestion: { status: "no_confident_suggestion", category: null }
            }) });

            assert(!hasButtons(root), "no buttons");
            equal(find(root, ".ai-feedback-status").textContent, MESSAGES.nothingToReview, "status");
        },

        async suggested_manager_sees_accept_and_correct() {
            const { root } = setup();

            equal(find(root, ".ai-feedback-accept").textContent, "Accept AI category", "accept label");
            equal(find(root, ".ai-feedback-correct").textContent, "Correct…", "correct label");
            equal(find(root, ".ai-feedback-status").textContent, MESSAGES.notReviewed, "not reviewed");
        },

        async historical_currently_suggested_has_buttons() {
            const { root } = setup({ current: ticket({ ai_eligibility: "historical" }) });

            assert(hasButtons(root), "buttons");
            equal(find(root, ".ai-feedback-note").textContent, MESSAGES.historical, "historical note");
        },

        async historical_not_currently_suggested_has_no_buttons() {
            const { root } = setup({ current: ticket({
                ai_eligibility: "historical",
                ai_suggestion: { status: "no_confident_suggestion", category: null }
            }) });

            assert(!hasButtons(root), "no buttons");
        },

        async other_staff_see_status_without_controls() {
            const { root } = setup({
                canManage: false,
                current: ticket({ ai_feedback: feedback() })
            });

            assert(!hasButtons(root), "no review buttons");
            assert(!find(root, ".ai-feedback-change"), "no change button");
            equal(
                find(root, ".ai-feedback-status").textContent,
                "Accepted by Alex Morgan · D(2026-12-01T10:05:00Z)",
                "status visible"
            );
        },

        async manager_without_review_and_other_staff_without_review() {
            const other = setup({ canManage: false });

            assert(!hasButtons(other.root), "no buttons for other staff");
            equal(find(other.root, ".ai-feedback-status").textContent, MESSAGES.notReviewed, "status");
        },

        async accept_posts_the_decision_and_version() {
            const updated = ticket({ version: 4, category: "REFUND", ai_feedback: feedback() });
            const { root, calls, updates, confirms } = setup({ responses: [updated] });

            click(root, ".ai-feedback-accept");
            await flush();

            equal(calls.length, 1, "one request");
            equal(calls[0].url, "/api/tickets/6/ai-feedback", "url");
            equal(calls[0].options.method, "POST", "method");
            equal(JSON.stringify(calls[0].body), JSON.stringify({ decision: "accepted", expected_version: 3 }), "body");
            assert(!("corrected_category" in calls[0].body), "no corrected category");
            equal(confirms.length, 0, "no confirmation needed");
            equal(updates.length, 1, "onUpdated");
            equal(updates[0].version, 4, "updated ticket passed on");
            equal(notice(root), "", "no notice");
        },

        async accept_over_a_different_category_asks_first() {
            const declined = setup({ confirmAnswer: false, current: ticket({ category: "Technical issue" }) });

            click(declined.root, ".ai-feedback-accept");
            await flush();

            equal(declined.confirms.length, 1, "asked");
            equal(
                declined.confirms[0],
                "This will change the final category from 'Technical issue' to 'REFUND'. Continue?",
                "confirmation text"
            );
            equal(declined.calls.length, 0, "declined: nothing sent");

            const accepted = setup({
                confirmAnswer: true,
                current: ticket({ category: "Technical issue" }),
                responses: [ticket({ version: 4, category: "REFUND", ai_feedback: feedback() })]
            });

            click(accepted.root, ".ai-feedback-accept");
            await flush();

            equal(accepted.calls.length, 1, "confirmed: sent");
        },

        async accept_over_the_same_category_does_not_ask() {
            const { root, confirms, calls } = setup({
                current: ticket({ category: "  refund " }),
                responses: [ticket({ version: 4, ai_feedback: feedback() })]
            });

            click(root, ".ai-feedback-accept");
            await flush();

            equal(confirms.length, 0, "no confirmation");
            equal(calls.length, 1, "sent");
        },

        async correction_to_a_model_label() {
            const { root, calls, updates } = setup({
                responses: [ticket({ version: 4, category: "PAYMENT" })]
            });

            click(root, ".ai-feedback-correct");
            const options = [...root.querySelectorAll("datalist option")].map(option => option.value);
            equal(JSON.stringify(options), JSON.stringify(MODEL_LABELS), "11 labels offered");
            equal(options.length, 11, "eleven");

            const input = find(root, ".ai-feedback-input");
            equal(input.getAttribute("list"), find(root, "datalist").id, "input uses the datalist");
            input.value = "PAYMENT";
            find(root, ".ai-feedback-form").requestSubmit();
            await flush();

            equal(JSON.stringify(calls[0].body), JSON.stringify({
                decision: "corrected", expected_version: 3, corrected_category: "PAYMENT"
            }), "body");
            equal(updates.length, 1, "updated");
        },

        async correction_to_free_text_keeps_the_text() {
            const { root, calls } = setup({ responses: [ticket({ version: 4 })] });

            await correctWith(root, "  Technical issue / VPN  ");

            equal(calls[0].body.corrected_category, "Technical issue / VPN", "trimmed, otherwise as typed");
        },

        async empty_correction_is_refused_locally() {
            const { root, calls } = setup();

            await correctWith(root, "    ");

            equal(calls.length, 0, "nothing sent");
            equal(notice(root), MESSAGES.emptyCategory, "message");
            assert(find(root, ".ai-feedback-form"), "form still open");
        },

        async cancel_closes_the_correction_form() {
            const { root, calls } = setup();

            click(root, ".ai-feedback-correct");
            click(root, ".ai-feedback-cancel");

            assert(!find(root, ".ai-feedback-form"), "form closed");
            assert(hasButtons(root), "buttons back");
            equal(calls.length, 0, "nothing sent");
        },

        async change_review_posts_a_new_review() {
            const { root, calls } = setup({
                current: ticket({ version: 5, category: "REFUND", ai_feedback: feedback() }),
                responses: [ticket({ version: 6, category: "Billing" })]
            });

            assert(!hasButtons(root), "buttons hidden behind Change review");
            click(root, ".ai-feedback-change");
            assert(hasButtons(root), "buttons shown");

            await correctWith(root, "Billing");

            equal(calls.length, 1, "one request");
            equal(calls[0].body.expected_version, 5, "current version");
            equal(calls[0].body.decision, "corrected", "new decision");
        },

        async success_then_refresh_shows_the_new_review() {
            const { panel, root, updates } = setup({
                responses: [ticket({
                    version: 4,
                    category: "Billing",
                    ai_feedback: feedback({
                        decision: "corrected",
                        corrected_category: "Billing",
                        resulting_category: "Billing",
                        review_count: 2,
                        reviewer: { id: 8, name: "Sam Lee" }
                    })
                })]
            });

            await correctWith(root, "Billing");

            // tickets.js re-renders with the returned ticket.
            panel.setTicket(updates[0], { canManage: true });

            equal(
                find(root, ".ai-feedback-status").textContent,
                "Corrected to Billing by Sam Lee · D(2026-12-01T10:05:00Z)",
                "status"
            );
            equal(find(root, ".ai-feedback-count").textContent, "2 reviews recorded (latest shown).", "count");
            assert(find(root, ".ai-feedback-change"), "change review offered");
            assert(!find(root, ".ai-feedback-form"), "form closed");
        },

        async stale_version_409_explains_and_reloads() {
            const { panel, root, conflicts, updates } = setup({
                responses: [apiError(409, "The ticket was changed by someone else. Reload and try again.")]
            });

            click(root, ".ai-feedback-accept");
            await flush();

            equal(notice(root), MESSAGES.conflict, "message");
            equal(conflicts.length, 1, "reload requested");
            equal(updates.length, 0, "no update");

            // The reload re-renders the same ticket at a newer version:
            // the explanation stays, stale controls are rebuilt.
            panel.setTicket(ticket({ version: 4, category: "Manual" }), { canManage: true });
            equal(notice(root), MESSAGES.conflict, "notice kept after reload");
            assert(hasButtons(root), "fresh controls");
        },

        async not_reviewable_409_uses_its_own_message() {
            const { root, conflicts } = setup({
                responses: [apiError(409, "This ticket has no AI suggestion to review.")]
            });

            click(root, ".ai-feedback-accept");
            await flush();

            equal(notice(root), MESSAGES.notReviewable, "message");
            equal(conflicts.length, 1, "reloaded");
        },

        async errors_422_403_503_and_network() {
            const cases_ = [
                [apiError(422, "A correction must differ from the AI suggestion. Accept it instead."),
                 "A correction must differ from the AI suggestion. Accept it instead."],
                [apiError(422, ""), MESSAGES.invalid],
                [apiError(403, "Forbidden"), MESSAGES.forbidden],
                [apiError(503, "AI review is currently unavailable."), MESSAGES.unavailable],
                [apiError(500, "Traceback: secret internal detail"), MESSAGES.failed],
                [new TypeError("Failed to fetch"), MESSAGES.failed]
            ];

            for (const [error, expected] of cases_) {
                const { root, conflicts } = setup({ responses: [error] });

                await correctWith(root, "PAYMENT");

                equal(notice(root), expected, `${error.status}`);
                equal(conflicts.length, 0, "no reload");
                assert(!find(root, ".ai-feedback-save").disabled, "controls enabled again");
                assert(!root.textContent.includes("secret internal"), "no technical detail");
            }
        },

        async authentication_errors_are_left_to_the_page() {
            const { root } = setup({ responses: [apiError(401, "Session expired", "auth")] });

            click(root, ".ai-feedback-accept");
            await flush();

            equal(notice(root), "", "no panel message");
        },

        async double_click_sends_one_request() {
            const pending = deferred();
            const { root, calls } = setup({ responses: [pending] });

            click(root, ".ai-feedback-accept");
            find(root, ".ai-feedback-accept").click();
            find(root, ".ai-feedback-correct").click();
            await flush();

            equal(calls.length, 1, "one request while pending");
            assert(find(root, ".ai-feedback-accept").disabled, "disabled while pending");
            equal(root.getAttribute("aria-busy"), "true", "busy");
            equal(notice(root), MESSAGES.saving, "saving");

            pending.resolve(ticket({ version: 4, ai_feedback: feedback() }));
            await flush();

            equal(root.getAttribute("aria-busy"), "false", "not busy");
        },

        async review_count_and_reviewer() {
            const { root } = setup({ current: ticket({
                ai_feedback: feedback({ review_count: 1, reviewer: { id: 1, name: "Jordan Admin" } })
            }) });

            equal(find(root, ".ai-feedback-count").textContent, "1 review recorded.", "single");
            assert(find(root, ".ai-feedback-status").textContent.includes("Jordan Admin"), "reviewer name");
        },

        async category_difference_wording_is_exact() {
            const differs = setup({ current: ticket({ ai_feedback: feedback({ category_differs_from_review: true }) }) });

            equal(
                find(differs.root, ".ai-feedback-warning").textContent,
                "Current final category does not match the recorded AI review.",
                "wording"
            );
            assert(!/edited|changed by/i.test(differs.root.textContent), "never claims an edit");

            const same = setup({ current: ticket({ ai_feedback: feedback() }) });
            assert(!find(same.root, ".ai-feedback-warning"), "no warning when equal");
        },

        async every_prediction_check_message() {
            const expected = {
                matched_current_model:
                    "The current model reproduces this prediction for the current ticket text.",
                different_current_prediction:
                    "The current ticket text does not reproduce this prediction.",
                model_version_unknown:
                    "Historical prediction: the original model version is unknown, so this prediction cannot be verified against the current model.",
                model_version_different:
                    "This prediction was produced by a different model version and was not compared against the current model.",
                model_unavailable:
                    "The current model is unavailable, so this prediction could not be checked.",
                check_failed:
                    "The prediction check could not be completed."
            };

            equal(Object.keys(CHECK_MESSAGES).length, 6, "six statuses");

            for (const [status, text] of Object.entries(expected)) {
                const { root } = setup({ current: ticket({ ai_feedback: feedback({ prediction_check: status }) }) });

                equal(find(root, ".ai-feedback-check").textContent, text, status);
                assert(!/edited/i.test(text), "never claims an edit");
            }

            const unknown = setup({ current: ticket({ ai_feedback: feedback({ prediction_check: "<b>x</b>" }) }) });
            assert(!find(unknown.root, ".ai-feedback-check"), "unknown status shows nothing");
        },

        async html_is_rendered_as_text() {
            const payload = "<img src=x onerror=\"window.__xss = 1\">";
            const { root, confirms } = setup({
                confirmAnswer: false,
                current: ticket({
                    category: payload,
                    predicted_category: "REFUND",
                    ai_feedback: feedback({
                        decision: "corrected",
                        corrected_category: payload,
                        resulting_category: payload,
                        reviewer: { id: 9, name: `<script>window.__xss = 2</script>${payload}` }
                    })
                })
            });

            await flush();

            equal(root.querySelectorAll("img, script").length, 0, "no elements created");
            assert(root.textContent.includes(payload), "shown literally");
            equal(window.__xss, undefined, "nothing executed");

            click(root, ".ai-feedback-change");
            click(root, ".ai-feedback-accept");
            assert(confirms[0].includes(payload), "confirm receives plain text");
        },

        async switching_tickets_resets_everything() {
            const pending = deferred();
            const { panel, root, updates } = setup({ responses: [apiError(503), pending] });

            click(root, ".ai-feedback-accept");
            await flush();
            equal(notice(root), MESSAGES.unavailable, "notice for ticket 6");

            click(root, ".ai-feedback-correct");
            assert(find(root, ".ai-feedback-form"), "form open");

            panel.setTicket(ticket({ id: 7, version: 1 }), { canManage: true });

            equal(notice(root), "", "notice cleared");
            assert(!find(root, ".ai-feedback-form"), "form closed");

            // A response for the previous ticket arriving late is ignored.
            click(root, ".ai-feedback-accept");
            panel.setTicket(ticket({ id: 8, version: 1 }), { canManage: true });
            pending.resolve(ticket({ id: 7, version: 2 }));
            await flush();

            equal(updates.length, 0, "late response ignored");
        },

        async closing_the_modal_clears_the_panel() {
            const { panel, root, calls } = setup({ current: ticket({ ai_feedback: feedback() }) });

            panel.setTicket(null);

            equal(root.querySelector(".ai-feedback-body").childElementCount, 0, "empty");
            assert(!hasButtons(root), "no controls");
            equal(calls.length, 0, "no request");
        },

        async module_never_requests_without_a_click() {
            const { calls } = setup({ current: ticket({ ai_feedback: feedback({ review_count: 4 }) }) });
            await flush();

            equal(calls.length, 0, "review_count is used; no history request");
        },

        async loading_the_script_twice_keeps_one_module() {
            const first = window.ResolveAIFeedback;

            await loadScript(MODULE_URL);

            assert(window.ResolveAIFeedback === first, "same module");
        },

        async phone_layout_stacks_buttons_without_overflow() {
            const frame = document.createElement("iframe");
            frame.style.width = "400px";
            frame.style.height = "700px";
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

            const { root } = setup({ current: ticket({
                category: "A very long final category name that must wrap on a phone screen width",
                ai_feedback: feedback({
                    decision: "corrected",
                    corrected_category: "Averyveryverylongcategorywithoutanyspacesatallthatmustwrapsafely",
                    resulting_category: "Averyveryverylongcategorywithoutanyspacesatallthatmustwrapsafely",
                    category_differs_from_review: true
                })
            }) });

            click(root, ".ai-feedback-change");
            doc.body.append(doc.adoptNode(root));
            await flush();

            const accept = root.querySelector(".ai-feedback-accept").getBoundingClientRect();
            const correct = root.querySelector(".ai-feedback-correct").getBoundingClientRect();

            const stacked = correct.top >= accept.bottom - 1;
            const overflow = doc.documentElement.scrollWidth > 400;

            frame.remove();

            assert(stacked, `buttons stack on a phone: ${JSON.stringify({ accept, correct })}`);
            assert(!overflow, "no horizontal scroll at 400 px");
            assert(accept.height >= 44 - 0.5, "touch-sized buttons");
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
