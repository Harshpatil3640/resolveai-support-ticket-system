"use strict";

// =========================================
// RESOLVEAI - AI FEEDBACK MONITORING (STAFF ONLY)
// =========================================
//
// The "AI Feedback (agent reviews)" section of the analytics page
// (Phase 13D). It shows GET /api/analytics/ai-feedback as returned:
// counts, rates with their numerators and denominators, breakdowns and
// the fixed disclaimer. These figures describe how staff responded to AI
// suggestions; they are not model accuracy.
//
// Rules this module keeps:
// * Rates are never calculated here. A rate is shown as "n of d", and
//   its percentage only when the API supplies a value; an interval only
//   when the API supplies one.
// * The current and historical cohorts are rendered separately and
//   never combined; the historical cohort has no review rate.
// * Everything is built with DOM nodes and textContent. Version filter
//   options carry index keys, never response text, as their values.
//
// Exposes window.ResolveAIFeedbackAnalytics.createSection({ request }),
// where request(url) resolves to the parsed JSON or rejects with an error
// carrying a safe .message.

(function () {

    if (window.ResolveAIFeedbackAnalytics) {
        return;
    }

    const URL = "/api/analytics/ai-feedback";
    const UNRECORDED = "unrecorded";
    const ALL = "all";

    const MESSAGES = Object.freeze({
        loading: "Loading AI feedback figures…",
        loadFailed: "Unable to load the AI feedback figures.",
        keptPrevious: "Unable to load the AI feedback figures. The figures shown are from the previous selection.",
        invalid: "The server returned an invalid AI feedback response.",
        filterLabel: "Model version",
        allVersions: "All versions",
        unrecordedVersion: "Unrecorded (before 13B)",
        showingAll: "Showing all model versions.",
        showingUnrecorded: "Showing predictions without a recorded model version (before 13B).",
        currentHeading: "Current cohort",
        currentIntro:
            "Predictions whose suggestion threshold was recorded when they were made. " +
            "Eligibility uses that stored threshold.",
        currentEmpty:
            "No current-cohort predictions yet. Current-cohort data will appear as new " +
            "tickets are created with recorded prediction thresholds.",
        historicalHeading: "Historical cohort",
        historicalIntro:
            "Predictions made before suggestion thresholds were recorded. Whether they " +
            "were shown as suggestions is unknown, so they have no review rate and are " +
            "never combined with the current cohort.",
        historicalEmpty: "No historical predictions in this selection.",
        categoryHeading: "By predicted category (current cohort)",
        categoryEmpty: "No current-cohort predictions by category yet.",
        bandHeading: "By model score band (current cohort, reviewed)",
        bandEmpty: "No reviewed current-cohort predictions yet.",
        versionHeading: "By model version",
        versionEmpty: "No predictions in this selection.",
        checkHeading: "Prediction checks recorded with the current reviews",
        notApplicable: "Not applicable",
        implicitNote: "Information only: never counted as accepted."
    });

    const CHECK_LABELS = Object.freeze({
        matched_current_model: "Reproduced by the current model",
        different_current_prediction: "Not reproduced by the current ticket text",
        model_version_unknown: "Original model version unknown",
        model_version_different: "Different model version",
        model_unavailable: "Model unavailable at review time",
        check_failed: "Check could not be completed"
    });


    // -----------------------------------------
    // Formatting (display only: nothing is calculated)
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

    function isCount(value) {
        return Number.isSafeInteger(value) && value >= 0;
    }

    function count(value) {
        return isCount(value) ? value.toLocaleString("en-IN") : "—";
    }

    function percent(value) {
        const text = (value * 100).toFixed(1);
        return `${text.endsWith(".0") ? text.slice(0, -2) : text}%`;
    }

    function isRate(rate) {
        return Boolean(
            rate &&
            isCount(rate.numerator) &&
            isCount(rate.denominator) &&
            rate.numerator <= rate.denominator
        );
    }

    // "24 of 30 (80%)", "6 of 29 (rate not shown: fewer than 30 reviews)",
    // "0 of 0 (not available)". The percentage and interval are the API's.
    function formatRate(rate, unit, minimum) {
        if (!isRate(rate)) {
            return MESSAGES.notApplicable;
        }

        const counts = `${count(rate.numerator)} of ${count(rate.denominator)}`;

        if (rate.denominator === 0) {
            return `${counts} (not available)`;
        }

        if (typeof rate.value !== "number" || !Number.isFinite(rate.value)) {
            return `${counts} (rate not shown: fewer than ${minimum} ${unit})`;
        }

        const interval = rate.interval &&
            Number.isFinite(rate.interval.low) &&
            Number.isFinite(rate.interval.high)
            ? `; 95% interval ${percent(rate.interval.low)}–${percent(rate.interval.high)}`
            : "";

        return `${counts} (${percent(rate.value)}${interval})`;
    }

    function bandLabel(lower, upper) {
        const low = Math.round(lower * 100);
        const high = Math.round(upper * 100);
        return high === 100 ? `${low}–100% (inclusive)` : `${low}–${high}%`;
    }


    // -----------------------------------------
    // Validation (the response shape the section relies on)
    // -----------------------------------------

    function isValidMetrics(data) {
        return Boolean(
            data &&
            typeof data === "object" &&
            typeof data.disclaimer === "string" &&
            isCount(data.total_tickets) &&
            data.current && typeof data.current === "object" &&
            data.historical && typeof data.historical === "object" &&
            Array.isArray(data.by_predicted_category) &&
            Array.isArray(data.by_confidence_band) &&
            Array.isArray(data.by_model_version) &&
            Array.isArray(data.prediction_check_breakdown)
        );
    }


    // -----------------------------------------
    // Tables
    // -----------------------------------------

    // A two-column "measure / value" table with row headers.
    function measureTable(caption, rows) {
        const wrapper = element("div", "table-responsive");
        const table = element("table", "analytics-table ai-feedback-measures");
        table.append(element("caption", "visually-hidden", caption));

        const head = element("thead");
        const headRow = element("tr");
        ["Measure", "Value"].forEach(text => {
            const th = element("th", undefined, text);
            th.scope = "col";
            headRow.append(th);
        });
        head.append(headRow);

        const body = element("tbody");
        rows.forEach(([label, value, note]) => {
            const row = element("tr");
            const th = element("th", undefined, label);
            th.scope = "row";
            const td = element("td", undefined, value);

            if (note) {
                td.append(element("span", "ai-feedback-row-note", note));
            }

            row.append(th, td);
            body.append(row);
        });

        table.append(head, body);
        wrapper.append(table);
        return wrapper;
    }

    // A table with column headers; the first cell of each row is a row header.
    function gridTable(caption, headers, rows, className) {
        const wrapper = element("div", "table-responsive");
        const table = element("table", `analytics-table ${className}`);
        table.append(element("caption", "visually-hidden", caption));

        const head = element("thead");
        const headRow = element("tr");
        headers.forEach(text => {
            const th = element("th", undefined, text);
            th.scope = "col";
            headRow.append(th);
        });
        head.append(headRow);

        const body = element("tbody");
        rows.forEach(cells => {
            const row = element("tr");
            cells.forEach((text, index) => {
                const cell = index === 0 ? element("th", undefined, text) : element("td", undefined, text);
                if (index === 0) {
                    cell.scope = "row";
                }
                row.append(cell);
            });
            body.append(row);
        });

        table.append(head, body);
        wrapper.append(table);
        return wrapper;
    }

    function panel(heading, intro) {
        const article = element("article", "analytics-panel ai-feedback-panel");
        const header = element("div", "analytics-panel-heading");
        header.append(element("h4", undefined, heading));

        if (intro) {
            header.append(element("p", undefined, intro));
        }

        article.append(header);
        return article;
    }


    // -----------------------------------------
    // Section
    // -----------------------------------------

    function createSection({ request }) {

        const root = element("div", "ai-feedback-analytics");

        // Filter
        const filterRow = element("div", "ai-feedback-filter");
        const label = element("label", "form-label", MESSAGES.filterLabel);
        const select = element("select", "form-select form-select-sm");
        select.id = "aiFeedbackVersionFilter";
        label.htmlFor = select.id;
        filterRow.append(label, select);

        const status = element("p", "ai-feedback-analytics-status");
        status.setAttribute("role", "status");
        status.setAttribute("aria-live", "polite");

        const disclaimer = element("div", "alert alert-warning small ai-feedback-disclaimer d-none");
        disclaimer.setAttribute("role", "note");

        const content = element("div", "ai-feedback-analytics-content");
        content.setAttribute("aria-busy", "false");

        root.append(filterRow, status, disclaimer, content);

        // Known model versions (from responses), by option key.
        const versions = [];
        let selection = ALL;
        let requestId = 0;
        let hasContent = false;

        function versionKey(version) {
            return `version-${versions.indexOf(version)}`;
        }

        function rememberVersions(data) {
            data.by_model_version.forEach(row => {
                if (row && typeof row.model_version === "string" && !versions.includes(row.model_version)) {
                    versions.push(row.model_version);
                }
            });
        }

        function renderFilterOptions() {
            const options = [[ALL, MESSAGES.allVersions]];

            [...versions].sort().forEach(version => {
                options.push([versionKey(version), version]);
            });

            options.push([UNRECORDED, MESSAGES.unrecordedVersion]);

            select.replaceChildren(...options.map(([key, text]) => {
                const option = element("option", undefined, text);
                option.value = key;
                return option;
            }));

            select.value = selection;
        }

        function urlFor(key) {
            if (key === UNRECORDED) {
                return `${URL}?unrecorded_version=true`;
            }

            if (key.startsWith("version-")) {
                const version = versions[Number(key.slice("version-".length))];

                if (typeof version === "string") {
                    return `${URL}?model_version=${encodeURIComponent(version)}`;
                }
            }

            return URL;
        }

        function describeSelection(data) {
            if (data.unrecorded_version_only === true) {
                return MESSAGES.showingUnrecorded;
            }

            if (typeof data.model_version_filter === "string") {
                return `Showing model version ${data.model_version_filter}.`;
            }

            return MESSAGES.showingAll;
        }

        // ---------- rendering ----------

        function renderCurrent(data, minimum) {
            const current = data.current;
            const article = panel(MESSAGES.currentHeading, MESSAGES.currentIntro);
            article.classList.add("ai-feedback-current");

            if (!isCount(current.eligible) || current.eligible + current.below_threshold === 0) {
                article.append(element("p", "analytics-empty-state", MESSAGES.currentEmpty));
                return article;
            }

            article.append(measureTable("Current cohort", [
                ["Eligible predictions (shown as suggestions)", count(current.eligible)],
                ["Below-threshold predictions", count(current.below_threshold)],
                ["Reviewed", count(current.reviewed)],
                ["Not reviewed", count(current.not_reviewed)],
                ["Accepted", count(current.accepted)],
                ["Corrected", count(current.corrected)],
                ["Corrected to a model label", count(current.corrected_to_model_label)],
                ["Corrected outside the model labels", count(current.corrected_outside_labels)],
                ["Implicit matches", count(current.implicit_matches), MESSAGES.implicitNote],
                ["Final category differs from the recorded review", count(current.category_differs_from_review)],
                ["Reviews changed", count(current.review_changed)],
                ["Review rate (reviewed of eligible)", formatRate(current.review_rate, "eligible predictions", minimum)],
                ["Acceptance rate (accepted of reviewed)", formatRate(current.acceptance_rate, "reviews", minimum)],
                ["Correction rate (corrected of reviewed)", formatRate(current.correction_rate, "reviews", minimum)]
            ]));

            return article;
        }

        function renderHistorical(data, minimum) {
            const historical = data.historical;
            const article = panel(MESSAGES.historicalHeading, MESSAGES.historicalIntro);
            article.classList.add("ai-feedback-historical");

            if (!isCount(historical.predictions) || historical.predictions === 0) {
                article.append(element("p", "analytics-empty-state", MESSAGES.historicalEmpty));
                return article;
            }

            article.append(measureTable("Historical cohort", [
                ["Historical predictions", count(historical.predictions)],
                ["Reviewed", count(historical.reviewed)],
                ["Accepted", count(historical.accepted)],
                ["Corrected", count(historical.corrected)],
                ["Corrected to a model label", count(historical.corrected_to_model_label)],
                ["Corrected outside the model labels", count(historical.corrected_outside_labels)],
                ["Final category differs from the recorded review", count(historical.category_differs_from_review)],
                ["Reviews changed", count(historical.review_changed)],
                ["Acceptance rate (accepted of reviewed)", formatRate(historical.acceptance_rate, "reviews", minimum)],
                ["Correction rate (corrected of reviewed)", formatRate(historical.correction_rate, "reviews", minimum)]
            ]));

            return article;
        }

        function renderCategories(data, minimum) {
            const article = panel(MESSAGES.categoryHeading);

            if (data.by_predicted_category.length === 0) {
                article.append(element("p", "analytics-empty-state", MESSAGES.categoryEmpty));
                return article;
            }

            article.append(gridTable(
                MESSAGES.categoryHeading,
                ["Predicted category", "Eligible", "Reviewed", "Accepted",
                    "Corrected to a model label", "Corrected outside the labels",
                    "Review rate", "Correction rate"],
                data.by_predicted_category.map(row => [
                    String(row.predicted_category),
                    count(row.eligible),
                    count(row.reviewed),
                    count(row.accepted),
                    count(row.corrected_to_model_label),
                    count(row.corrected_outside_labels),
                    formatRate(row.review_rate, "eligible predictions", minimum),
                    formatRate(row.correction_rate, "reviews", minimum)
                ]),
                "ai-feedback-categories"
            ));

            return article;
        }

        function renderBands(data, minimum) {
            const article = panel(MESSAGES.bandHeading);

            if (data.by_confidence_band.length === 0) {
                article.append(element("p", "analytics-empty-state", MESSAGES.bandEmpty));
                return article;
            }

            article.append(gridTable(
                MESSAGES.bandHeading,
                ["Model score band", "Reviewed", "Accepted", "Corrected", "Correction rate"],
                data.by_confidence_band.map(row => [
                    bandLabel(row.lower, row.upper),
                    count(row.reviewed),
                    count(row.accepted),
                    count(row.corrected),
                    formatRate(row.correction_rate, "reviews", minimum)
                ]),
                "ai-feedback-bands"
            ));

            return article;
        }

        function renderVersions(data, minimum) {
            const article = panel(MESSAGES.versionHeading);

            if (data.by_model_version.length === 0) {
                article.append(element("p", "analytics-empty-state", MESSAGES.versionEmpty));
                return article;
            }

            const rows = [];

            data.by_model_version.forEach(row => {
                const name = typeof row.label === "string" ? row.label : String(row.model_version);
                const current = row.current || {};
                const historical = row.historical || {};

                rows.push([
                    name, "Current",
                    count(current.eligible), count(current.reviewed),
                    count(current.accepted), count(current.corrected),
                    formatRate(current.review_rate, "eligible predictions", minimum),
                    formatRate(current.acceptance_rate, "reviews", minimum),
                    formatRate(current.correction_rate, "reviews", minimum)
                ]);
                rows.push([
                    name, "Historical",
                    count(historical.predictions), count(historical.reviewed),
                    count(historical.accepted), count(historical.corrected),
                    MESSAGES.notApplicable,
                    formatRate(historical.acceptance_rate, "reviews", minimum),
                    formatRate(historical.correction_rate, "reviews", minimum)
                ]);
            });

            article.append(gridTable(
                MESSAGES.versionHeading,
                ["Model version", "Cohort", "Eligible / predictions", "Reviewed", "Accepted",
                    "Corrected", "Review rate", "Acceptance rate", "Correction rate"],
                rows,
                "ai-feedback-versions"
            ));

            return article;
        }

        function renderChecks(data) {
            const article = panel(MESSAGES.checkHeading);

            article.append(gridTable(
                MESSAGES.checkHeading,
                ["Check", "Reviews"],
                data.prediction_check_breakdown
                    .filter(row => Object.prototype.hasOwnProperty.call(CHECK_LABELS, row.status))
                    .map(row => [CHECK_LABELS[row.status], count(row.count)]),
                "ai-feedback-checks"
            ));

            return article;
        }

        function render(data) {
            const minimum = isCount(data.min_rate_sample) ? data.min_rate_sample : 30;

            disclaimer.textContent = data.disclaimer;
            disclaimer.classList.remove("d-none");

            const totals = element(
                "p",
                "ai-feedback-totals",
                `${describeSelection(data)} Tickets: ${count(data.total_tickets)} · ` +
                `with an AI prediction: ${count(data.total_predictions)} · ` +
                `without one: ${count(data.no_prediction)}.`
            );

            const cohorts = element("div", "ai-feedback-cohorts");
            cohorts.append(renderCurrent(data, minimum), renderHistorical(data, minimum));

            content.replaceChildren(
                totals,
                cohorts,
                renderCategories(data, minimum),
                renderBands(data, minimum),
                renderVersions(data, minimum),
                renderChecks(data)
            );
        }

        // ---------- loading ----------

        async function load(key = selection) {
            const current = ++requestId;
            selection = key;

            status.textContent = MESSAGES.loading;
            status.className = "ai-feedback-analytics-status";
            content.setAttribute("aria-busy", "true");

            try {
                const data = await request(urlFor(key));

                if (current !== requestId) {
                    return;
                }

                if (!isValidMetrics(data)) {
                    throw new Error(MESSAGES.invalid);
                }

                rememberVersions(data);
                renderFilterOptions();
                render(data);
                hasContent = true;
                status.textContent = "";

            } catch (error) {

                if (current !== requestId) {
                    return;
                }

                status.className = "ai-feedback-analytics-status ai-feedback-analytics-error";
                status.textContent = hasContent
                    ? MESSAGES.keptPrevious
                    : ((error && error.message === MESSAGES.invalid) ? MESSAGES.invalid : MESSAGES.loadFailed);

            } finally {

                if (current === requestId) {
                    content.setAttribute("aria-busy", "false");
                }

            }
        }

        select.addEventListener("change", () => {
            load(select.value);
        });

        renderFilterOptions();

        return Object.freeze({ element: root, load });

    }

    window.ResolveAIFeedbackAnalytics = Object.freeze({ createSection, MESSAGES, CHECK_LABELS });

})();
