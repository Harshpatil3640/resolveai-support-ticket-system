"use strict";

// =========================================
// RESOLVEAI - AI SUGGESTION REVIEW (STAFF ONLY)
// =========================================
//
// The "AI review" panel of the ticket details modal (Phase 13D). Staff who
// manage a ticket (an administrator, or the agent it is assigned to) can
// accept the AI suggestion or correct it; every staff member sees the
// current review. Each decision is a new review recorded by
// POST /api/tickets/{id}/ai-feedback; earlier reviews are kept.
//
// The server decides everything (permissions, eligibility, versions):
// hiding a button here is a convenience, never the security boundary.
//
// Everything is built with DOM nodes and textContent. Ticket-derived text
// (categories, reviewer names) is never parsed as HTML and never placed in
// an attribute.
//
// Exposes window.ResolveAIFeedback.createPanel({ request, confirm,
// formatDate, onUpdated, onConflict }):
//   request(url, options)  resolves to the parsed JSON or rejects with an
//                          error carrying .status and a safe .message;
//   confirm(message)       true to continue (window.confirm by default);
//   formatDate(value)      display text for a timestamp;
//   onUpdated(ticket)      receives the updated StaffTicketRead;
//   onConflict()           reloads the ticket after a 409.

(function () {

    if (window.ResolveAIFeedback) {
        return;
    }

    // The model's category labels (suggestions only: any category may be
    // entered, and the server validates it).
    const MODEL_LABELS = Object.freeze([
        "ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE",
        "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION"
    ]);

    const MAX_CATEGORY_LENGTH = 100;

    // The server's fixed 409 text for a ticket without a suggestion.
    const NOT_REVIEWABLE_DETAIL = "This ticket has no AI suggestion to review.";

    const MESSAGES = Object.freeze({
        heading: "AI review",
        notReviewed: "The AI suggestion has not been reviewed yet.",
        nothingToReview: "No confident AI suggestion: there is nothing to review.",
        accept: "Accept AI category",
        correct: "Correct…",
        changeReview: "Change review",
        cancel: "Cancel",
        saveCorrection: "Save correction",
        saving: "Saving…",
        correctionLabel: "Correct category",
        correctionHelp: "Choose a model category or type another one (up to 100 characters).",
        emptyCategory: "Enter a category.",
        longCategory: "The category must contain at most 100 characters.",
        categoryDiffers: "Current final category does not match the recorded AI review.",
        historical: "Historical prediction: the suggestion threshold in force at the time was not recorded.",
        conflict: "This ticket was changed by someone else. Reload to see the latest version.",
        notReviewable: NOT_REVIEWABLE_DETAIL,
        forbidden: "You cannot manage this ticket, so you cannot review its AI suggestion.",
        unavailable: "AI review is temporarily unavailable. Try again later.",
        invalid: "The review could not be saved. Check the category and try again.",
        failed: "Unable to record the AI review. Please try again.",
        invalidResponse: "The server returned an invalid response."
    });

    const CHECK_MESSAGES = Object.freeze({
        matched_current_model:
            "The current model reproduces this prediction for the current ticket text.",
        different_current_prediction:
            "The current ticket text does not reproduce this prediction.",
        model_version_unknown:
            "Historical prediction: the original model version is unknown, so this " +
            "prediction cannot be verified against the current model.",
        model_version_different:
            "This prediction was produced by a different model version and was not " +
            "compared against the current model.",
        model_unavailable:
            "The current model is unavailable, so this prediction could not be checked.",
        check_failed:
            "The prediction check could not be completed."
    });

    let datalistCounter = 0;


    // -----------------------------------------
    // Helpers
    // -----------------------------------------

    function element(tag, className, text) {
        const node = document.createElement(tag);

        if (className) {
            node.className = className;
        }

        if (text !== undefined) {
            node.textContent = text;
        }

        return node;
    }

    function button(text, className) {
        const node = element("button", `btn btn-sm ${className}`, text);
        node.type = "button";
        return node;
    }

    function sameCategory(first, second) {
        if (typeof first !== "string" || typeof second !== "string") {
            return first === second;
        }

        return first.trim().toLowerCase() === second.trim().toLowerCase();
    }

    function isReviewable(ticket) {
        if (ticket.ai_eligibility === "suggested") {
            return true;
        }

        return ticket.ai_eligibility === "historical" &&
            Boolean(ticket.ai_suggestion) &&
            ticket.ai_suggestion.status === "suggested";
    }

    function isValidFeedback(feedback) {
        return Boolean(
            feedback &&
            (feedback.decision === "accepted" || feedback.decision === "corrected") &&
            typeof feedback.resulting_category === "string" &&
            feedback.reviewer &&
            typeof feedback.reviewer.name === "string" &&
            Number.isSafeInteger(feedback.review_count)
        );
    }


    // -----------------------------------------
    // Panel
    // -----------------------------------------

    function createPanel({
        request,
        confirm = message => window.confirm(message),
        formatDate = value => String(value),
        onUpdated = () => {},
        onConflict = () => {}
    }) {

        const root = element("section", "ai-feedback");
        root.id = "aiFeedback";
        root.setAttribute("aria-labelledby", "aiFeedbackHeading");

        const heading = element("h6", "ai-feedback-heading", MESSAGES.heading);
        heading.id = "aiFeedbackHeading";

        const body = element("div", "ai-feedback-body");
        const notice = element("p", "ai-feedback-notice d-none");
        notice.setAttribute("role", "status");
        notice.setAttribute("aria-live", "polite");

        root.append(heading, body, notice);

        let ticket = null;
        let canManage = false;
        let busy = false;
        let correcting = false;
        let changing = false;
        let generation = 0;

        function showNotice(text, kind = "danger") {
            notice.textContent = text;
            notice.className = `ai-feedback-notice ai-feedback-notice-${kind}`;
        }

        function clearNotice() {
            notice.textContent = "";
            notice.className = "ai-feedback-notice d-none";
        }

        function setBusy(value) {
            busy = value;
            root.setAttribute("aria-busy", value ? "true" : "false");
            root.querySelectorAll("button, input").forEach(control => {
                control.disabled = value;
            });
        }

        // ---------- rendering ----------

        function renderStatus(container) {
            const feedback = ticket.ai_feedback;

            if (!isValidFeedback(feedback)) {
                container.append(element(
                    "p",
                    "ai-feedback-status",
                    isReviewable(ticket) ? MESSAGES.notReviewed : MESSAGES.nothingToReview
                ));
                return;
            }

            const reviewer = feedback.reviewer.name;
            const when = formatDate(feedback.reviewed_at);
            const summary = feedback.decision === "accepted"
                ? `Accepted by ${reviewer} · ${when}`
                : `Corrected to ${feedback.resulting_category} by ${reviewer} · ${when}`;

            container.append(element("p", "ai-feedback-status", summary));

            const count = feedback.review_count;
            container.append(element(
                "p",
                "ai-feedback-count",
                count === 1 ? "1 review recorded." : `${count} reviews recorded (latest shown).`
            ));

            if (feedback.category_differs_from_review === true) {
                container.append(element(
                    "p",
                    "ai-feedback-warning",
                    MESSAGES.categoryDiffers
                ));
            }

            if (Object.prototype.hasOwnProperty.call(CHECK_MESSAGES, feedback.prediction_check)) {
                container.append(element(
                    "p",
                    "ai-feedback-check",
                    CHECK_MESSAGES[feedback.prediction_check]
                ));
            }
        }

        function renderActions(container) {
            const actions = element("div", "ai-feedback-actions");

            const accept = button(MESSAGES.accept, "btn-success ai-feedback-accept");
            accept.addEventListener("click", submitAcceptance);

            const correct = button(MESSAGES.correct, "btn-outline-primary ai-feedback-correct");
            correct.addEventListener("click", () => {
                correcting = true;
                render();
                root.querySelector(".ai-feedback-input")?.focus();
            });

            actions.append(accept, correct);
            container.append(actions);
        }

        function renderCorrectionForm(container) {
            const form = element("form", "ai-feedback-form");
            form.noValidate = true;

            const listId = `aiFeedbackLabels${++datalistCounter}`;
            const inputId = `${listId}Input`;

            const label = element("label", "form-label ai-feedback-label", MESSAGES.correctionLabel);
            label.htmlFor = inputId;

            const input = element("input", "form-control form-control-sm ai-feedback-input");
            input.type = "text";
            input.id = inputId;
            input.maxLength = MAX_CATEGORY_LENGTH;
            input.autocomplete = "off";
            input.setAttribute("list", listId);

            const datalist = element("datalist");
            datalist.id = listId;
            MODEL_LABELS.forEach(value => {
                const option = document.createElement("option");
                option.value = value;
                datalist.append(option);
            });

            const help = element("div", "form-text", MESSAGES.correctionHelp);

            const buttons = element("div", "ai-feedback-actions");
            const save = button(MESSAGES.saveCorrection, "btn-primary ai-feedback-save");
            save.type = "submit";
            const cancel = button(MESSAGES.cancel, "btn-outline-secondary ai-feedback-cancel");
            cancel.addEventListener("click", () => {
                correcting = false;
                clearNotice();
                render();
            });
            buttons.append(save, cancel);

            form.addEventListener("submit", event => {
                event.preventDefault();
                submitCorrection(input.value);
            });

            form.append(label, input, datalist, help, buttons);
            container.append(form);
        }

        function render() {
            body.replaceChildren();

            if (!ticket) {
                return;
            }

            renderStatus(body);

            if (ticket.ai_eligibility === "historical") {
                body.append(element("p", "ai-feedback-note", MESSAGES.historical));
            }

            if (!canManage || !isReviewable(ticket)) {
                return;
            }

            const reviewed = isValidFeedback(ticket.ai_feedback);

            if (correcting) {
                renderCorrectionForm(body);
            } else if (!reviewed || changing) {
                renderActions(body);
            } else {
                const change = button(MESSAGES.changeReview, "btn-link ai-feedback-change");
                change.addEventListener("click", () => {
                    changing = true;
                    render();
                });
                const row = element("div", "ai-feedback-actions");
                row.append(change);
                body.append(row);
            }

            setBusy(busy);
        }

        // ---------- submitting ----------

        async function submit(decision, correctedCategory) {
            if (busy || !ticket) {
                return;
            }

            const submitted = ticket;
            const current = ++generation;
            const payload = { decision, expected_version: submitted.version };

            if (decision === "corrected") {
                payload.corrected_category = correctedCategory;
            }

            clearNotice();
            setBusy(true);
            showNotice(MESSAGES.saving, "muted");

            try {
                const updated = await request(
                    `/api/tickets/${submitted.id}/ai-feedback`,
                    {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(payload)
                    }
                );

                if (current !== generation) {
                    return;
                }

                if (!updated || updated.id !== submitted.id) {
                    throw new Error(MESSAGES.invalidResponse);
                }

                correcting = false;
                changing = false;
                clearNotice();
                setBusy(false);
                onUpdated(updated);

            } catch (error) {

                if (current !== generation) {
                    return;
                }

                setBusy(false);

                if (error && error.kind === "auth") {
                    clearNotice();
                    return;
                }

                const status = error && error.status;

                if (status === 409) {
                    const notReviewable = error.message === NOT_REVIEWABLE_DETAIL;
                    correcting = false;
                    changing = false;
                    render();
                    showNotice(
                        notReviewable ? MESSAGES.notReviewable : MESSAGES.conflict,
                        "warning"
                    );
                    onConflict();
                } else if (status === 403) {
                    showNotice(MESSAGES.forbidden);
                } else if (status === 503) {
                    showNotice(MESSAGES.unavailable, "warning");
                } else if (status === 422) {
                    showNotice((error && error.message) || MESSAGES.invalid);
                } else {
                    showNotice(MESSAGES.failed);
                }
            }
        }

        function submitAcceptance() {
            if (busy || !ticket) {
                return;
            }

            const predicted = ticket.predicted_category;
            const final = ticket.category;

            if (
                typeof final === "string" &&
                final.trim() !== "" &&
                !sameCategory(final, predicted)
            ) {
                const proceed = confirm(
                    `This will change the final category from '${final}' to '${predicted}'. Continue?`
                );

                if (!proceed) {
                    return;
                }
            }

            submit("accepted");
        }

        function submitCorrection(value) {
            if (busy || !ticket) {
                return;
            }

            const category = typeof value === "string" ? value.trim() : "";

            if (!category) {
                showNotice(MESSAGES.emptyCategory);
                return;
            }

            if (category.length > MAX_CATEGORY_LENGTH) {
                showNotice(MESSAGES.longCategory);
                return;
            }

            submit("corrected", category);
        }

        // ---------- ticket changes ----------

        // Show the panel for a staff ticket (or reset it with null). A
        // different ticket discards everything; a new version of the same
        // ticket (after a review, an edit or a reload) keeps only a notice
        // that explains the reload.
        function setTicket(next, options = {}) {
            const sameTicket = Boolean(ticket && next && ticket.id === next.id);

            generation++;
            busy = false;
            correcting = false;
            changing = false;
            canManage = Boolean(next && options.canManage);
            ticket = next && Number.isSafeInteger(next.id) ? next : null;

            if (!sameTicket) {
                clearNotice();
            }

            root.setAttribute("aria-busy", "false");
            render();
        }

        return Object.freeze({ element: root, setTicket });

    }

    window.ResolveAIFeedback = Object.freeze({
        createPanel,
        MESSAGES,
        CHECK_MESSAGES,
        MODEL_LABELS
    });

})();
