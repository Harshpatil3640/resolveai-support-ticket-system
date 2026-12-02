"""AI feedback monitoring metrics and GET /api/analytics/ai-feedback (Phase 13D, task 9).

Tickets and reviews are written directly with the ORM so every count is
known by construction. Uses conftest's in-memory database; resolveai.db is
never used. These figures describe staff responses to suggestions; none
of these tests measures model accuracy.
"""

import dataclasses
import json
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from scipy.stats import binomtest
from sqlalchemy import event
from sqlalchemy.orm import Session

import app.api.routes.analytics as analytics_routes
import app.api.routes.tickets as tickets_routes
from app.models import Ticket, TicketAIFeedback, User
from app.models.ticket_ai_feedback import PREDICTION_CHECK_STATUSES
from app.schemas.analytics import (
    AI_FEEDBACK_DISCLAIMER,
    MIN_RATE_SAMPLE,
    AIFeedbackMetrics,
    ModelVersionRow,
)
from app.services.ai_feedback_metrics import (
    CONFIDENCE_BANDS,
    confidence_band,
    get_ai_feedback_metrics,
    make_rate,
    wilson_interval,
)


URL = "/api/analytics/ai-feedback"


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


@pytest.fixture
def people(create_user: Callable[..., User]) -> SimpleNamespace:
    return SimpleNamespace(
        customer=create_user(email="owner@example.test", role="customer", name="Private Customer"),
        agent=create_user(email="reviewer@example.test", role="agent", name="Reviewer Agent"),
        admin=create_user(email="boss@example.test", role="admin", name="Reviewer Admin"),
    )


def _ticket(db: Session, people, *, predicted="REFUND", confidence=0.9, version="v1",
            threshold=0.7, category=None, title="Ticket title") -> Ticket:
    ticket = Ticket(
        title=title,
        description="Private description text.",
        creator=people.customer,
        predicted_category=predicted,
        prediction_confidence=confidence if predicted else None,
        prediction_model_version=version if predicted else None,
        prediction_min_confidence=threshold if predicted else None,
        category=category,
    )
    db.add(ticket)
    db.commit()
    return ticket


def _review(db: Session, ticket: Ticket, reviewer: User, *, decision="accepted", corrected=None,
            label=None, check="matched_current_model") -> None:
    recorded = ticket.prediction_min_confidence
    db.add(
        TicketAIFeedback(
            ticket_id=ticket.id,
            reviewer_user_id=reviewer.id,
            decision=decision,
            corrected_category=corrected,
            corrected_to_model_label=label,
            predicted_category=ticket.predicted_category,
            prediction_confidence=ticket.prediction_confidence,
            prediction_model_version=ticket.prediction_model_version,
            prediction_min_confidence=recorded if recorded is not None and 0 <= recorded <= 1 else None,
            review_min_confidence=0.7,
            prediction_check=check,
        )
    )
    db.commit()


def _many(db, people, count, *, reviewed=0, corrected=0, **ticket_fields) -> None:
    """``count`` eligible tickets; the first ``reviewed`` are reviewed, the
    first ``corrected`` of those corrected (to a model label)."""

    for index in range(count):
        ticket = _ticket(db, people, **ticket_fields)
        if index < reviewed:
            if index < corrected:
                _review(db, ticket, people.agent, decision="corrected", corrected="PAYMENT", label=True)
            else:
                _review(db, ticket, people.agent)


@pytest.fixture
def mixed(db_session: Session, people) -> None:
    """The hand-counted fixture used by the definition tests.

    Current cohort (threshold 0.70, version v1):
      c1 REFUND 0.95  accepted, final REFUND
      c2 REFUND 0.85  corrected PAYMENT (model label), final PAYMENT
      c3 PAYMENT 0.75 corrected "Technical issue" (outside), final "Other" -> differs
      c4 ACCOUNT 0.80 accepted, then corrected "Billing" (outside), final " billing "
      c5 REFUND 0.90  not reviewed, final "refund" -> implicit match
      c6 REFUND 0.90  not reviewed, no final category
      c7 REFUND 0.50  below threshold, final REFUND
      c8 ORDER 0.6999 below threshold
    Historical:
      h1 REFUND 0.95  no version, no threshold; accepted, final REFUND
      h2 PAYMENT 0.40 v1, no threshold; corrected "Refund" (label), final "Other" -> differs
      h3 ACCOUNT 0.90 v1, invalid threshold 1.5; not reviewed, final ACCOUNT
    No prediction: n1.
    """

    db, p = db_session, people
    c1 = _ticket(db, p, confidence=0.95, category="REFUND")
    _review(db, c1, p.agent, check="matched_current_model")
    c2 = _ticket(db, p, confidence=0.85, category="PAYMENT")
    _review(db, c2, p.agent, decision="corrected", corrected="PAYMENT", label=True,
            check="different_current_prediction")
    c3 = _ticket(db, p, predicted="PAYMENT", confidence=0.75, category="Other")
    _review(db, c3, p.admin, decision="corrected", corrected="Technical issue", label=False,
            check="model_unavailable")
    c4 = _ticket(db, p, predicted="ACCOUNT", confidence=0.80, category=" billing ")
    _review(db, c4, p.agent, check="matched_current_model")
    _review(db, c4, p.admin, decision="corrected", corrected="Billing", label=False, check="check_failed")
    _ticket(db, p, confidence=0.90, category="refund")
    _ticket(db, p, confidence=0.90)
    _ticket(db, p, confidence=0.50, category="REFUND")
    _ticket(db, p, predicted="ORDER", confidence=0.6999)
    h1 = _ticket(db, p, confidence=0.95, version=None, threshold=None, category="REFUND")
    _review(db, h1, p.agent, check="model_version_unknown")
    h2 = _ticket(db, p, predicted="PAYMENT", confidence=0.40, threshold=None, category="Other")
    _review(db, h2, p.agent, decision="corrected", corrected="Refund", label=True,
            check="model_version_different")
    _ticket(db, p, predicted="ACCOUNT", confidence=0.90, threshold=1.5, category="ACCOUNT")
    _ticket(db, p, predicted=None)


def _counts(model) -> dict:
    return {
        key: value
        for key, value in model.model_dump().items()
        if isinstance(value, int) and not isinstance(value, bool)
    }


# ---------------------------------------------------------------------------
# Definitions
# ---------------------------------------------------------------------------


def test_empty_database(db_session: Session) -> None:
    metrics = get_ai_feedback_metrics(db_session)

    assert (metrics.total_tickets, metrics.no_prediction, metrics.total_predictions) == (0, 0, 0)
    assert metrics.current.review_rate.model_dump() == {
        "numerator": 0, "denominator": 0, "value": None, "interval": None,
    }
    assert metrics.by_predicted_category == metrics.by_confidence_band == metrics.by_model_version == []
    assert [row.count for row in metrics.prediction_check_breakdown] == [0] * 6
    assert metrics.disclaimer == AI_FEEDBACK_DISCLAIMER


def test_totals_and_current_cohort(db_session: Session, mixed: None) -> None:
    metrics = get_ai_feedback_metrics(db_session)

    assert (metrics.total_tickets, metrics.no_prediction, metrics.total_predictions) == (12, 1, 11)
    assert _counts(metrics.current) == {
        "eligible": 6, "below_threshold": 2, "reviewed": 4, "accepted": 1, "corrected": 3,
        "not_reviewed": 2, "implicit_matches": 1, "corrected_to_model_label": 1,
        "corrected_outside_labels": 2, "category_differs_from_review": 1, "review_changed": 1,
    }
    assert (metrics.current.review_rate.numerator, metrics.current.review_rate.denominator) == (4, 6)
    assert (metrics.current.acceptance_rate.numerator, metrics.current.acceptance_rate.denominator) == (1, 4)
    assert (metrics.current.correction_rate.numerator, metrics.current.correction_rate.denominator) == (3, 4)


def test_historical_cohort(db_session: Session, mixed: None) -> None:
    historical = get_ai_feedback_metrics(db_session).historical

    assert _counts(historical) == {
        "predictions": 3, "reviewed": 2, "accepted": 1, "corrected": 1,
        "corrected_to_model_label": 1, "corrected_outside_labels": 0,
        "category_differs_from_review": 1, "review_changed": 0,
    }
    assert "review_rate" not in historical.model_dump()
    assert (historical.correction_rate.numerator, historical.correction_rate.denominator) == (1, 2)


def test_every_prediction_check_status_is_counted(db_session: Session, mixed: None) -> None:
    breakdown = get_ai_feedback_metrics(db_session).prediction_check_breakdown

    # One current review per status for c1-c4 (c4's latest), and h1, h2.
    assert [(row.status, row.count) for row in breakdown] == [
        (status, 1) for status in PREDICTION_CHECK_STATUSES
    ]


def test_predicted_category_breakdown_is_current_only(db_session: Session, mixed: None) -> None:
    rows = {row.predicted_category: row for row in get_ai_feedback_metrics(db_session).by_predicted_category}

    assert sorted(rows) == ["ACCOUNT", "ORDER", "PAYMENT", "REFUND"]
    assert (rows["REFUND"].eligible, rows["REFUND"].reviewed, rows["REFUND"].accepted,
            rows["REFUND"].corrected, rows["REFUND"].corrected_to_model_label) == (4, 2, 1, 1, 1)
    # h1 (historical REFUND, reviewed) and h2 (historical PAYMENT) never appear.
    assert (rows["PAYMENT"].eligible, rows["PAYMENT"].reviewed, rows["PAYMENT"].corrected_outside_labels) == (1, 1, 1)
    assert (rows["ACCOUNT"].eligible, rows["ACCOUNT"].reviewed) == (1, 1)  # h3 excluded
    assert (rows["ORDER"].eligible, rows["ORDER"].reviewed) == (0, 0)


def test_confidence_band_breakdown_is_current_reviews_only(db_session: Session, mixed: None) -> None:
    bands = [(row.lower, row.upper, row.reviewed, row.accepted, row.corrected)
             for row in get_ai_feedback_metrics(db_session).by_confidence_band]

    # c3 0.75; c2 0.85 and c4 0.80; c1 0.95. h1 (0.95) is historical.
    assert bands == [(0.7, 0.8, 1, 0, 1), (0.8, 0.9, 2, 0, 2), (0.9, 1.0, 1, 1, 0)]


def test_model_version_breakdown_keeps_cohorts_apart(db_session: Session, mixed: None) -> None:
    rows = get_ai_feedback_metrics(db_session).by_model_version

    assert [(row.model_version, row.label) for row in rows] == [
        ("v1", "v1"), (None, "Unrecorded (before 13B)"),
    ]
    v1, unrecorded = rows

    assert (v1.current.eligible, v1.current.reviewed) == (6, 4)
    assert (v1.historical.predictions, v1.historical.reviewed, v1.historical.corrected) == (2, 1, 1)
    assert (unrecorded.current.eligible, unrecorded.current.below_threshold) == (0, 0)
    assert (unrecorded.historical.predictions, unrecorded.historical.accepted) == (1, 1)


def test_implicit_matches_are_never_accepted(db_session: Session, people) -> None:
    for _ in range(3):
        _ticket(db_session, people, category="REFUND")  # matches, never reviewed

    current = get_ai_feedback_metrics(db_session).current

    assert (current.implicit_matches, current.reviewed, current.accepted, current.not_reviewed) == (3, 0, 0, 3)


def test_latest_review_decides_and_earlier_ones_are_counted_as_changes(db_session: Session, people) -> None:
    ticket = _ticket(db_session, people, category="REFUND")
    _review(db_session, ticket, people.agent, decision="corrected", corrected="Billing", label=False)
    _review(db_session, ticket, people.admin, decision="corrected", corrected="PAYMENT", label=True)
    _review(db_session, ticket, people.agent)  # accepted last

    current = get_ai_feedback_metrics(db_session).current

    assert (current.reviewed, current.accepted, current.corrected, current.review_changed) == (1, 1, 0, 1)
    assert current.category_differs_from_review == 0  # REFUND == accepted REFUND


@pytest.mark.parametrize(
    ("final", "differs"),
    [("PAYMENT", 0), ("  payment ", 0), ("Payment issue", 1), (None, 1)],
)
def test_category_differs_from_the_latest_review(db_session: Session, people, final, differs) -> None:
    ticket = _ticket(db_session, people, category=final)
    _review(db_session, ticket, people.agent)  # REFUND accepted first
    _review(db_session, ticket, people.agent, decision="corrected", corrected="PAYMENT", label=True)

    assert get_ai_feedback_metrics(db_session).current.category_differs_from_review == differs


@pytest.mark.parametrize("threshold", [None, 1.5, -0.2])
def test_unknown_or_invalid_thresholds_are_historical(db_session: Session, people, threshold) -> None:
    ticket = _ticket(db_session, people, confidence=0.99, threshold=threshold)
    _review(db_session, ticket, people.agent)

    metrics = get_ai_feedback_metrics(db_session)

    assert (metrics.current.eligible, metrics.current.below_threshold, metrics.current.reviewed) == (0, 0, 0)
    assert (metrics.historical.predictions, metrics.historical.reviewed) == (1, 1)
    assert metrics.by_predicted_category == metrics.by_confidence_band == []


def test_stored_threshold_decides_eligibility(db_session: Session, people) -> None:
    _ticket(db_session, people, confidence=0.80, threshold=0.90)  # below its recorded 0.90
    _ticket(db_session, people, confidence=0.20, threshold=0.10)  # above its recorded 0.10
    _ticket(db_session, people, confidence=0.70, threshold=0.70)  # exactly at it

    current = get_ai_feedback_metrics(db_session).current

    assert (current.eligible, current.below_threshold) == (2, 1)


def test_current_setting_changes_nothing(client: TestClient, admin_headers, db_session, mixed, monkeypatch) -> None:
    before = client.get(URL, headers=admin_headers).json()

    for module in (analytics_routes, tickets_routes):
        monkeypatch.setattr(
            module, "settings", dataclasses.replace(module.settings, ai_category_min_confidence=0.99)
        )

    after = client.get(URL, headers=admin_headers).json()

    assert after == before


# ---------------------------------------------------------------------------
# Rates and sample sizes
# ---------------------------------------------------------------------------


def test_29_and_30_observations(db_session: Session, people) -> None:
    # 30 eligible, 29 reviewed (6 corrected).
    _many(db_session, people, 30, reviewed=29, corrected=6)
    current = get_ai_feedback_metrics(db_session).current

    assert current.review_rate.model_dump() == {"numerator": 29, "denominator": 30, "value": 29 / 30, "interval": None}
    assert current.acceptance_rate.model_dump() == {"numerator": 23, "denominator": 29, "value": None, "interval": None}
    assert current.correction_rate.model_dump() == {"numerator": 6, "denominator": 29, "value": None, "interval": None}

    # The 30th review.
    last = db_session.query(Ticket).order_by(Ticket.id.desc()).first()
    _review(db_session, last, people.agent)
    current = get_ai_feedback_metrics(db_session).current
    low, high = wilson_interval(6, 30)

    assert current.acceptance_rate.model_dump() == {"numerator": 24, "denominator": 30, "value": 0.8, "interval": None}
    assert current.correction_rate.model_dump() == {
        "numerator": 6, "denominator": 30, "value": 0.2, "interval": {"low": low, "high": high},
    }


def test_zero_denominators_have_no_value(db_session: Session, people) -> None:
    _ticket(db_session, people, confidence=0.1)  # below threshold only

    current = get_ai_feedback_metrics(db_session).current

    for rate in (current.review_rate, current.acceptance_rate, current.correction_rate):
        assert (rate.denominator, rate.value, rate.interval) == (0, None, None)


def test_small_category_stays_hidden_inside_a_large_sample(db_session: Session, people) -> None:
    _many(db_session, people, 31, reviewed=31, corrected=5, predicted="REFUND")
    _many(db_session, people, 3, reviewed=3, corrected=2, predicted="PAYMENT")

    metrics = get_ai_feedback_metrics(db_session)
    rows = {row.predicted_category: row for row in metrics.by_predicted_category}

    assert metrics.current.correction_rate.value == 7 / 34
    assert metrics.current.correction_rate.interval is not None
    assert rows["REFUND"].correction_rate.value == 5 / 31
    assert rows["PAYMENT"].correction_rate.model_dump() == {
        "numerator": 2, "denominator": 3, "value": None, "interval": None,
    }
    assert rows["PAYMENT"].review_rate.value is None


def test_small_model_version_stays_hidden_inside_a_large_sample(db_session: Session, people) -> None:
    _many(db_session, people, 31, reviewed=31, corrected=4, version="v1")
    _many(db_session, people, 3, reviewed=3, corrected=1, version="v2")

    metrics = get_ai_feedback_metrics(db_session)
    rows = {row.model_version: row for row in metrics.by_model_version}

    assert metrics.current.acceptance_rate.value == 29 / 34
    assert rows["v1"].current.acceptance_rate.value == 27 / 31
    assert rows["v2"].current.acceptance_rate.model_dump() == {
        "numerator": 2, "denominator": 3, "value": None, "interval": None,
    }
    assert rows["v2"].current.correction_rate.interval is None


def test_small_confidence_band_stays_hidden(db_session: Session, people) -> None:
    _many(db_session, people, 30, reviewed=30, corrected=3, confidence=0.95)
    _many(db_session, people, 2, reviewed=2, corrected=1, confidence=0.75)

    bands = {row.lower: row for row in get_ai_feedback_metrics(db_session).by_confidence_band}

    assert bands[0.9].correction_rate.value == 0.1 and bands[0.9].correction_rate.interval is not None
    assert bands[0.7].correction_rate.value is None


def test_only_correction_rates_have_intervals(db_session: Session, people) -> None:
    _many(db_session, people, 40, reviewed=40, corrected=8)
    current = get_ai_feedback_metrics(db_session).current

    assert current.review_rate.interval is None
    assert current.acceptance_rate.interval is None
    assert current.correction_rate.interval is not None


# ---------------------------------------------------------------------------
# Wilson interval
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("successes", "trials", "low", "high"),
    [
        # Newcombe (1998), Statistics in Medicine 17:857-872, Table I, method 3.
        (81, 263, 0.2553, 0.3662),
        (15, 148, 0.0624, 0.1605),
        (0, 20, 0.0000, 0.1611),
        (1, 29, 0.0061, 0.1718),
    ],
)
def test_wilson_matches_published_values(successes, trials, low, high) -> None:
    computed = wilson_interval(successes, trials)

    assert (round(computed[0], 4), round(computed[1], 4)) == (low, high)


@pytest.mark.parametrize("trials", [30, 31, 47, 100, 263])
def test_wilson_matches_scipy_for_every_count(trials: int) -> None:
    for successes in range(trials + 1):
        reference = binomtest(successes, trials).proportion_ci(confidence_level=0.95, method="wilson")
        low, high = wilson_interval(successes, trials)

        assert low == pytest.approx(reference.low, abs=1e-9)
        assert high == pytest.approx(reference.high, abs=1e-9)
        assert low <= successes / trials <= high


def test_make_rate_threshold() -> None:
    assert MIN_RATE_SAMPLE == 30
    assert make_rate(3, 29, with_interval=True).model_dump() == {
        "numerator": 3, "denominator": 29, "value": None, "interval": None,
    }
    assert make_rate(3, 30).interval is None
    assert make_rate(0, 30, with_interval=True).interval.low == 0.0
    assert make_rate(30, 30, with_interval=True).interval.high == 1.0


@pytest.mark.parametrize(
    ("confidence", "band"),
    [(0.0, 0), (0.0999, 0), (0.1, 1), (0.3, 3), (0.6999999, 6), (0.7, 7), (0.8, 8), (0.9, 9), (0.9999, 9), (1.0, 9)],
)
def test_confidence_bands(confidence: float, band: int) -> None:
    assert len(CONFIDENCE_BANDS) == 10
    assert CONFIDENCE_BANDS[-1] == (0.9, 1.0)
    assert confidence_band(confidence) == band


# ---------------------------------------------------------------------------
# Model-version filter
# ---------------------------------------------------------------------------


def test_filter_by_version(db_session: Session, mixed: None) -> None:
    metrics = get_ai_feedback_metrics(db_session, model_version="v1")

    # Predictions of v1 only: c1-c8, h2, h3. Tickets without a prediction
    # have no version and are not included.
    assert (metrics.total_tickets, metrics.no_prediction, metrics.total_predictions) == (10, 0, 10)
    assert (metrics.current.eligible, metrics.current.reviewed) == (6, 4)
    assert (metrics.historical.predictions, metrics.historical.reviewed) == (2, 1)
    assert sum(row.count for row in metrics.prediction_check_breakdown) == 5
    assert [row.model_version for row in metrics.by_model_version] == ["v1"]
    assert metrics.model_version_filter == "v1" and metrics.unrecorded_version_only is False


def test_filter_by_unrecorded_version(db_session: Session, mixed: None) -> None:
    metrics = get_ai_feedback_metrics(db_session, unrecorded_version_only=True)

    assert (metrics.total_tickets, metrics.no_prediction, metrics.total_predictions) == (1, 0, 1)
    assert (metrics.current.eligible, metrics.current.below_threshold) == (0, 0)
    assert (metrics.historical.predictions, metrics.historical.accepted) == (1, 1)
    assert [row.label for row in metrics.by_model_version] == ["Unrecorded (before 13B)"]
    assert metrics.by_predicted_category == []


def test_filter_by_unknown_version_is_empty(db_session: Session, mixed: None) -> None:
    metrics = get_ai_feedback_metrics(db_session, model_version="v9")

    assert (metrics.total_tickets, metrics.total_predictions) == (0, 0)


def test_filters_cannot_be_combined(db_session: Session) -> None:
    with pytest.raises(ValueError):
        get_ai_feedback_metrics(db_session, model_version="v1", unrecorded_version_only=True)


# ---------------------------------------------------------------------------
# Query count
# ---------------------------------------------------------------------------


def _statements(db: Session, run) -> list[str]:
    statements: list[str] = []
    engine = db.get_bind()

    def record(conn, cursor, statement, *args):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        run()
    finally:
        event.remove(engine, "before_cursor_execute", record)

    return statements


@pytest.mark.parametrize("tickets", [3, 40])
def test_one_query_whatever_the_number_of_tickets(db_session: Session, people, tickets: int) -> None:
    _many(db_session, people, tickets, reviewed=tickets, corrected=1)
    db_session.expire_all()

    statements = _statements(db_session, lambda: get_ai_feedback_metrics(db_session))

    assert len(statements) == 1
    # No ticket text is selected.
    assert "tickets.title" not in statements[0] and "tickets.description" not in statements[0]


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


def test_requires_authentication(client: TestClient) -> None:
    assert client.get(URL).status_code == 401


def test_customers_are_refused(client: TestClient, customer_headers) -> None:
    assert client.get(URL, headers=customer_headers).status_code == 403


@pytest.mark.parametrize("role_headers", ["admin_headers", "agent_headers"])
def test_staff_can_read(client: TestClient, request, role_headers) -> None:
    response = client.get(URL, headers=request.getfixturevalue(role_headers))

    assert response.status_code == 200
    assert response.json()["disclaimer"] == AI_FEEDBACK_DISCLAIMER


@pytest.mark.parametrize(
    "query",
    [
        "?model_version=bad version",
        "?model_version=-leading-dash",
        "?model_version=" + "x" * 65,
        "?model_version=",
        "?unrecorded_version=maybe",
        "?model_version=v1&unrecorded_version=true",
    ],
)
def test_invalid_queries_are_422(client: TestClient, admin_headers, query: str) -> None:
    assert client.get(URL + query, headers=admin_headers).status_code == 422


def test_api_filters(client: TestClient, admin_headers, mixed) -> None:
    by_version = client.get(URL + "?model_version=v1", headers=admin_headers).json()
    unrecorded = client.get(URL + "?unrecorded_version=true", headers=admin_headers).json()

    assert (by_version["total_predictions"], by_version["model_version_filter"]) == (10, "v1")
    assert (unrecorded["total_predictions"], unrecorded["unrecorded_version_only"]) == (1, True)
    assert unrecorded["by_model_version"][0]["label"] == "Unrecorded (before 13B)"


def _keys(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _keys(item)}
    return set()


def test_response_contains_no_private_information(client: TestClient, admin_headers, mixed, people) -> None:
    response = client.get(URL, headers=admin_headers)
    text = response.text

    for private in ("Ticket title", "Private description", "Private Customer", "Reviewer Agent",
                    "Reviewer Admin", people.agent.email, people.customer.email, "Technical issue",
                    "Billing", "Other"):
        assert private not in text, private

    keys = _keys(response.json())
    for forbidden in ("id", "ticket_id", "ticket_ids", "title", "description", "reviewer",
                      "reviewer_user_id", "name", "email", "corrected_category"):
        assert forbidden not in keys, forbidden


def test_existing_analytics_endpoints_are_unchanged(client: TestClient, admin_headers) -> None:
    for path in ("/api/analytics/summary", "/api/analytics/operations",
                 "/api/analytics/model-performance", "/api/analytics/model-status"):
        assert client.get(path, headers=admin_headers).status_code == 200, path


def test_api_matches_the_service(client: TestClient, admin_headers, db_session, mixed) -> None:
    api = client.get(URL, headers=admin_headers).json()
    service = json.loads(get_ai_feedback_metrics(db_session).model_dump_json())

    assert api == service
    # The response validates back against its own schema.
    assert AIFeedbackMetrics.model_validate(api).model_dump(mode="json") == api


def test_model_version_label_must_match_its_version(db_session, mixed) -> None:
    row = get_ai_feedback_metrics(db_session).by_model_version[1].model_dump()

    assert row["label"] == "Unrecorded (before 13B)"

    with pytest.raises(ValidationError):
        ModelVersionRow.model_validate({**row, "label": "v1"})
