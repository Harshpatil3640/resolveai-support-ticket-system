"use strict";

// =========================================
// RESOLVEAI - AI SUGGESTION EXPLANATION (STAFF ONLY)
// =========================================
//
// A collapsed "Why this suggestion?" panel for the ticket details
// modal. It loads GET /api/tickets/{id}/ai-explanation only when staff
// open it, at most once per ticket version while the modal stays open.
//
// Everything is built with DOM nodes and textContent. Ticket-derived
// terms are never parsed as HTML and never put into attributes. The
// panel only displays: it never changes the ticket or its category.
//
// Exposes window.ResolveAIExplanation.createPanel({ request }), where
// request(url) resolves to the parsed JSON response or rejects.

(function () {

    if (window.ResolveAIExplanation) {
        return;
    }

    const MESSAGES = Object.freeze({
        loading: "Loading explanation…",
        loadFailed: "Unable to load the AI explanation.",
        invalid: "The server returned an invalid explanation.",
        prediction_mismatch: "Explanation unavailable: stored prediction cannot be verified " +
            "against the current model and ticket text.",
        model_unavailable: "AI explanation is currently unavailable.",
        unsupported_model: "AI explanation is currently unavailable.",
        explanation_failed: "AI explanation is currently unavailable.",
        no_prediction: "No AI prediction was made for this ticket, so there is nothing to explain.",
        invalid_input: "Explanation unavailable: the ticket text cannot be used by the model.",
        noTerms: "No recognised model terms were found in this ticket. " +
            "The result is based on the model baseline.",
        truncated: "Explanation uses the first 2,000 characters of the ticket text.",
        disclaimer: "These terms explain the model's ranking, not whether its prediction is correct."
    });

    const MINUS = "−";


    // -----------------------------------------
    // Formatting
    // -----------------------------------------

    function isNumber(value) {
        return typeof value === "number" && Number.isFinite(value);
    }

    function formatSigned(value) {
        const magnitude = Math.abs(value).toFixed(2);

        if (magnitude === "0.00") {
            return "0.00";
        }

        return (value > 0 ? "+" : MINUS) + magnitude;
    }

    function formatPercent(score, digits = 1) {
        return `${(score * 100).toFixed(digits)}%`;
    }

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


    // -----------------------------------------
    // Validation (the response shape the panel relies on)
    // -----------------------------------------

    function isCandidate(value) {
        return Boolean(
            value &&
            typeof value.category === "string" &&
            isNumber(value.score)
        );
    }

    function isTermList(value) {
        return Array.isArray(value) && value.length <= 5 && value.every(term =>
            term &&
            typeof term.term === "string" &&
            isNumber(term.contribution) &&
            Number.isSafeInteger(term.occurrences)
        );
    }

    function isValidExplanation(body) {

        if (!body || typeof body !== "object") {
            return false;
        }

        if (body.status === "unavailable") {
            return typeof body.reason === "string";
        }

        return Boolean(
            body.status === "available" &&
            isCandidate(body.top_candidate) &&
            isCandidate(body.compared_with) &&
            isNumber(body.min_confidence) &&
            isNumber(body.baseline_term) &&
            isNumber(body.feature_evidence_total) &&
            isNumber(body.supporting_total) &&
            isNumber(body.opposing_total) &&
            Number.isSafeInteger(body.supporting_term_count) &&
            Number.isSafeInteger(body.opposing_term_count) &&
            isTermList(body.supporting_terms) &&
            isTermList(body.opposing_terms) &&
            typeof body.no_recognised_terms === "boolean"
        );

    }


    // -----------------------------------------
    // Rendering
    // -----------------------------------------

    function renderTermColumn(side, heading, terms, total, count, maxMagnitude, emptyText) {

        const column = element("div", `ai-explanation-column ai-explanation-${side}`);
        column.dataset.side = side;

        column.append(element("h6", "ai-explanation-column-heading", heading));

        if (terms.length === 0) {
            column.append(element("p", "ai-explanation-empty", emptyText));
            return column;
        }

        const list = element("ul", "ai-term-list");

        terms.forEach(term => {

            const item = element("li", "ai-term-row");

            const label = element("span", "ai-term", term.term);

            const track = element("span", "ai-term-bar-track");
            track.setAttribute("aria-hidden", "true");

            const bar = element("span", "ai-term-bar");
            const width = maxMagnitude > 0
                ? Math.max(2, Math.abs(term.contribution) / maxMagnitude * 100)
                : 0;
            bar.style.width = `${Math.min(100, width).toFixed(1)}%`;
            track.append(bar);

            const value = element("span", "ai-term-value", formatSigned(term.contribution));

            item.append(label, track, value);
            list.append(item);

        });

        column.append(list);

        const termWord = count === 1 ? "term" : "terms";
        const hidden = count - terms.length;
        const summary = hidden > 0
            ? `Total ${formatSigned(total)} across ${count} ${termWord} (${hidden} not shown)`
            : `Total ${formatSigned(total)} across ${count} ${termWord}`;

        column.append(element("p", "ai-explanation-total", summary));

        return column;

    }


    function renderAvailable(body, container) {

        const top = body.top_candidate.category;
        const other = body.compared_with.category;
        const suggested = body.suggestion_status === "suggested";

        container.append(element(
            "p",
            "ai-explanation-headline",
            suggested
                ? `AI suggestion: ${top}`
                : `No confident AI suggestion. Top candidate: ${top} (not suggested).`
        ));

        container.append(element(
            "p",
            "ai-explanation-meta",
            `Model score ${formatPercent(body.top_candidate.score)} · ` +
            `Threshold ${formatPercent(body.min_confidence, 0)} (uncalibrated)`
        ));

        container.append(element(
            "p",
            "ai-explanation-compared",
            `Compared with next candidate: ${other} (${formatPercent(body.compared_with.score)})`
        ));

        if (body.no_recognised_terms) {

            container.append(element("p", "ai-explanation-note", MESSAGES.noTerms));

        } else {

            container.append(element("h6", "ai-explanation-heading", "Terms in this ticket"));

            const all = body.supporting_terms.concat(body.opposing_terms);
            const maxMagnitude = all.reduce(
                (max, term) => Math.max(max, Math.abs(term.contribution)),
                0
            );

            const columns = element("div", "ai-explanation-columns");

            columns.append(
                renderTermColumn(
                    "supporting",
                    `Supporting ${top}`,
                    body.supporting_terms,
                    body.supporting_total,
                    body.supporting_term_count,
                    maxMagnitude,
                    `No terms in this ticket favour ${top}.`
                ),
                renderTermColumn(
                    "opposing",
                    `Favouring ${other}`,
                    body.opposing_terms,
                    body.opposing_total,
                    body.opposing_term_count,
                    maxMagnitude,
                    `No terms in this ticket favour ${other}.`
                )
            );

            container.append(columns);

        }

        const baseline = body.baseline_term;
        const favours = formatSigned(baseline) === "0.00"
            ? "favours neither"
            : `favours ${baseline > 0 ? top : other}`;

        container.append(element(
            "p",
            "ai-explanation-baseline",
            `Model baseline: ${formatSigned(baseline)} (${favours})`
        ));

        if (!body.no_recognised_terms && body.lead_mainly_from === "model_baseline") {

            container.append(element(
                "p",
                "ai-explanation-note",
                `Most of ${top}'s lead over ${other} comes from the model baseline, ` +
                "not from terms in this ticket."
            ));

        }

        if (body.input_truncated === true) {
            container.append(element("p", "ai-explanation-note", MESSAGES.truncated));
        }

        container.append(element("p", "ai-explanation-disclaimer", MESSAGES.disclaimer));

    }


    function renderUnavailable(body, container) {

        const text = Object.prototype.hasOwnProperty.call(MESSAGES, body.reason)
            ? MESSAGES[body.reason]
            : MESSAGES.model_unavailable;

        container.append(element("p", "ai-explanation-unavailable", text));

    }


    // -----------------------------------------
    // Panel
    // -----------------------------------------

    function createPanel({ request }) {

        const details = element("details", "ai-explanation");
        details.id = "aiExplanation";

        const summary = element("summary", "ai-explanation-toggle", "Why this suggestion?");

        const body = element("div", "ai-explanation-body");
        body.id = "aiExplanationBody";
        body.setAttribute("aria-live", "polite");

        details.append(summary, body);

        let ticketKey = null;
        let ticketId = null;
        let loadedKey = null;
        let inFlightKey = null;
        let generation = 0;

        function setBusy(busy) {
            body.setAttribute("aria-busy", busy ? "true" : "false");
        }

        function showMessage(text, className) {
            body.replaceChildren(element("p", className, text));
        }

        function showError() {

            const message = element("p", "ai-explanation-error", MESSAGES.loadFailed);

            const retry = element("button", "btn btn-sm btn-outline-secondary", "Try again");
            retry.type = "button";
            retry.className += " ai-explanation-retry";
            retry.addEventListener("click", load);

            body.replaceChildren(message, retry);

        }

        async function load() {

            if (ticketKey === null || loadedKey === ticketKey || inFlightKey === ticketKey) {
                return;
            }

            const key = ticketKey;
            const current = ++generation;
            inFlightKey = key;

            setBusy(true);
            showMessage(MESSAGES.loading, "ai-explanation-loading");

            try {

                const response = await request(`/api/tickets/${ticketId}/ai-explanation`);

                if (current !== generation) {
                    return;
                }

                body.replaceChildren();

                if (!isValidExplanation(response)) {
                    showMessage(MESSAGES.invalid, "ai-explanation-error");
                    loadedKey = key;
                    return;
                }

                if (response.status === "available") {
                    renderAvailable(response, body);
                } else {
                    renderUnavailable(response, body);
                }

                loadedKey = key;

            } catch (error) {

                if (current !== generation) {
                    return;
                }

                // Not cached: opening again (or "Try again") retries.
                showError();

            } finally {

                if (current === generation) {
                    inFlightKey = null;
                    setBusy(false);
                }

            }

        }

        details.addEventListener("toggle", () => {
            if (details.open) {
                load();
            }
        });

        // Show the panel for a ticket (or reset it with null). A new
        // ticket, or a new version of the same ticket, collapses the
        // panel and discards what was loaded.
        function setTicket(ticket) {

            const key = ticket && Number.isSafeInteger(ticket.id)
                ? `${ticket.id}:${ticket.version}:${ticket.updated_at}`
                : null;

            if (key === ticketKey) {
                return;
            }

            generation++;
            ticketKey = key;
            ticketId = key === null ? null : ticket.id;
            loadedKey = null;
            inFlightKey = null;
            details.open = false;
            setBusy(false);
            body.replaceChildren();

        }

        return Object.freeze({ element: details, setTicket, load });

    }

    window.ResolveAIExplanation = Object.freeze({ createPanel, MESSAGES });

})();
