"""AI suggestion eligibility and thresholds (Phase 13D, task 5).

A prediction is judged against the threshold recorded when it was made
(``tickets.prediction_min_confidence``); a historical prediction without
one is ``historical`` and is shown against the current
``AI_CATEGORY_MIN_CONFIDENCE``. Changing the setting never changes the
eligibility or the suggestion of a ticket with a recorded threshold.
Uses conftest's in-memory database; resolveai.db is never used.
"""

import dataclasses
import inspect
import itertools
import math
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

import app.api.routes.tickets as tickets_routes
import app.services.analytics_service as analytics_service
from app.main import app
from app.ml.predictor import (
    AI_ELIGIBILITIES,
    AI_ELIGIBILITY_BELOW_THRESHOLD,
    AI_ELIGIBILITY_HISTORICAL,
    AI_ELIGIBILITY_NO_PREDICTION,
    AI_ELIGIBILITY_SUGGESTED,
    NO_CONFIDENT_SUGGESTION,
    SUGGESTED,
    UNAVAILABLE,
    describe_eligibility,
    describe_suggestion,
    is_review_eligible,
    recorded_threshold,
    suggestion_threshold,
)
from app.models import Ticket, User
from app.services.analytics_service import get_ai_prediction_distribution
from app.services.ticket_service import create_ticket


INVALID_THRESHOLDS = [1.5, -0.1, math.nan, math.inf, -math.inf, True, False, "0.7", object()]


def _eligibility(category="REFUND", score=0.8, threshold=0.7) -> str:
    return describe_eligibility(
        predicted_category=category,
        score=score,
        prediction_min_confidence=threshold,
    )


def _suggestion(score, *, current=0.7, stored=None, category="REFUND") -> dict:
    return describe_suggestion(
        predicted_category=category,
        score=score,
        model_version="v1",
        min_confidence=current,
        prediction_min_confidence=stored,
    )


# ---------------------------------------------------------------------------
# describe_eligibility
# ---------------------------------------------------------------------------


def test_eligibility_values() -> None:
    assert AI_ELIGIBILITIES == ("no_prediction", "suggested", "below_threshold", "historical")


@pytest.mark.parametrize("category", [None, ""])
@pytest.mark.parametrize("threshold", [0.7, None])
def test_no_prediction(category, threshold) -> None:
    assert _eligibility(category, 0.99, threshold) == AI_ELIGIBILITY_NO_PREDICTION


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.71, AI_ELIGIBILITY_SUGGESTED),
        (0.70, AI_ELIGIBILITY_SUGGESTED),  # >= : exactly at the threshold
        (1.0, AI_ELIGIBILITY_SUGGESTED),
        (0.6999999999, AI_ELIGIBILITY_BELOW_THRESHOLD),
        (0.69, AI_ELIGIBILITY_BELOW_THRESHOLD),
        (0.0, AI_ELIGIBILITY_BELOW_THRESHOLD),
    ],
)
def test_new_prediction_against_the_stored_default_threshold(score, expected) -> None:
    assert _eligibility(score=score, threshold=0.70) == expected


@pytest.mark.parametrize(
    ("threshold", "score", "expected"),
    [
        (0.90, 0.95, AI_ELIGIBILITY_SUGGESTED),
        (0.90, 0.90, AI_ELIGIBILITY_SUGGESTED),
        (0.90, 0.8999999, AI_ELIGIBILITY_BELOW_THRESHOLD),
        (0.90, 0.80, AI_ELIGIBILITY_BELOW_THRESHOLD),
        (0.50, 0.55, AI_ELIGIBILITY_SUGGESTED),
        (0.0, 0.0, AI_ELIGIBILITY_SUGGESTED),
        (1.0, 1.0, AI_ELIGIBILITY_SUGGESTED),
        (1.0, 0.999, AI_ELIGIBILITY_BELOW_THRESHOLD),
    ],
)
def test_new_prediction_against_a_custom_stored_threshold(threshold, score, expected) -> None:
    assert _eligibility(score=score, threshold=threshold) == expected


@pytest.mark.parametrize("score", [0.99, 0.70, 0.10, None])
def test_prediction_without_a_recorded_threshold_is_historical(score) -> None:
    assert _eligibility(score=score, threshold=None) == AI_ELIGIBILITY_HISTORICAL


@pytest.mark.parametrize("threshold", INVALID_THRESHOLDS)
def test_an_untrusted_stored_threshold_is_treated_as_unknown(threshold) -> None:
    assert recorded_threshold(threshold) is None
    assert _eligibility(score=0.99, threshold=threshold) == AI_ELIGIBILITY_HISTORICAL
    assert suggestion_threshold(prediction_min_confidence=threshold, current_min_confidence=0.7) == 0.7


@pytest.mark.parametrize("score", [None, math.nan, math.inf, True, "0.9"])
def test_unusable_score_with_a_recorded_threshold_is_below_threshold(score) -> None:
    assert _eligibility(score=score, threshold=0.7) == AI_ELIGIBILITY_BELOW_THRESHOLD


def test_eligibility_never_depends_on_the_current_setting() -> None:
    # No parameter for it: eligibility is decided from stored data only.
    parameters = set(inspect.signature(describe_eligibility).parameters)

    assert parameters == {"predicted_category", "score", "prediction_min_confidence"}


# ---------------------------------------------------------------------------
# describe_suggestion: which threshold is applied
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("current", [0.0, 0.5, 0.7, 0.9, 1.0])
def test_stored_threshold_is_used_whatever_the_setting(current) -> None:
    above = _suggestion(0.80, current=current, stored=0.70)
    below = _suggestion(0.80, current=current, stored=0.90)

    assert (above["status"], above["category"], above["min_confidence"]) == (SUGGESTED, "REFUND", 0.70)
    assert (below["status"], below["category"], below["min_confidence"]) == (
        NO_CONFIDENT_SUGGESTION,
        None,
        0.90,
    )


@pytest.mark.parametrize(
    ("current", "status"),
    [(0.70, SUGGESTED), (0.80, SUGGESTED), (0.8000001, NO_CONFIDENT_SUGGESTION), (0.90, NO_CONFIDENT_SUGGESTION)],
)
def test_historical_prediction_is_shown_against_the_current_setting(current, status) -> None:
    result = _suggestion(0.80, current=current, stored=None)

    assert result["status"] == status
    assert result["min_confidence"] == current


def test_no_prediction_reports_the_applied_threshold() -> None:
    result = _suggestion(None, current=0.7, stored=None, category=None)

    assert result["status"] == UNAVAILABLE
    assert result["min_confidence"] == 0.7


def test_existing_calls_without_a_stored_threshold_are_unchanged() -> None:
    # Phase 13B callers pass only the current setting.
    result = describe_suggestion(
        predicted_category="REFUND", score=0.70, model_version="v1", min_confidence=0.70
    )

    assert (result["status"], result["min_confidence"]) == (SUGGESTED, 0.70)


@pytest.mark.parametrize(
    ("score", "stored", "current"),
    list(
        itertools.product(
            [0.0, 0.69, 0.7, 0.7000001, 0.85, 0.9, 1.0],
            [0.0, 0.7, 0.9, 1.0],
            [0.5, 0.7, 0.9],
        )
    ),
)
def test_suggestion_and_eligibility_agree_at_every_boundary(score, stored, current) -> None:
    suggested = _suggestion(score, current=current, stored=stored)["status"] == SUGGESTED

    assert suggested == (_eligibility(score=score, threshold=stored) == AI_ELIGIBILITY_SUGGESTED)


# ---------------------------------------------------------------------------
# is_review_eligible (decision D3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("eligibility", "suggestion_status", "expected"),
    [
        (AI_ELIGIBILITY_SUGGESTED, SUGGESTED, True),
        (AI_ELIGIBILITY_HISTORICAL, SUGGESTED, True),
        (AI_ELIGIBILITY_HISTORICAL, NO_CONFIDENT_SUGGESTION, False),
        (AI_ELIGIBILITY_BELOW_THRESHOLD, NO_CONFIDENT_SUGGESTION, False),
        # Even if a caller passed an inconsistent status.
        (AI_ELIGIBILITY_BELOW_THRESHOLD, SUGGESTED, False),
        (AI_ELIGIBILITY_NO_PREDICTION, UNAVAILABLE, False),
        (AI_ELIGIBILITY_NO_PREDICTION, SUGGESTED, False),
    ],
)
def test_review_eligibility(eligibility, suggestion_status, expected) -> None:
    assert is_review_eligible(eligibility=eligibility, suggestion_status=suggestion_status) is expected


# ---------------------------------------------------------------------------
# API: ai_suggestion and the explanation endpoint
# ---------------------------------------------------------------------------


def _set_threshold(monkeypatch: pytest.MonkeyPatch, value: float) -> None:
    monkeypatch.setattr(
        tickets_routes,
        "settings",
        dataclasses.replace(tickets_routes.settings, ai_category_min_confidence=value),
    )


def _create(client: TestClient, headers: dict[str, str]) -> dict:
    response = client.post(
        "/api/tickets",
        json={"title": "Refund not received", "description": "I want my refund."},
        headers=headers,
    )

    assert response.status_code == 201, response.text

    return response.json()


def _suggestion_seen(client: TestClient, ticket_id: int, headers: dict[str, str]) -> list[dict]:
    """ai_suggestion from retrieve and list, and the explanation's view."""

    retrieved = client.get(f"/api/tickets/{ticket_id}", headers=headers).json()
    listed = [t for t in client.get("/api/tickets", headers=headers).json() if t["id"] == ticket_id]
    explained = client.get(f"/api/tickets/{ticket_id}/ai-explanation", headers=headers).json()

    return [
        retrieved["ai_suggestion"],
        listed[0]["ai_suggestion"],
        {
            "status": explained["suggestion_status"],
            "min_confidence": explained["min_confidence"],
        },
    ]


def _assert_seen(seen: list[dict], status: str, threshold: float) -> None:
    for view in seen:
        assert (view["status"], view["min_confidence"]) == (status, threshold), view


@pytest.fixture
def unexplained(no_category_model):
    """After creation, explanations use an unavailable model (they still
    report the suggestion state and threshold)."""

    def _switch() -> None:
        app.state.category_model = no_category_model

    return _switch


def test_new_ticket_keeps_its_suggestion_when_the_setting_rises(
    client: TestClient,
    admin_headers: dict[str, str],
    fake_category_model,
    monkeypatch: pytest.MonkeyPatch,
    unexplained,
) -> None:
    fake_category_model("REFUND", 0.80)
    ticket = _create(client, admin_headers)
    unexplained()

    assert ticket["ai_suggestion"]["status"] == SUGGESTED

    _set_threshold(monkeypatch, 0.90)

    _assert_seen(_suggestion_seen(client, ticket["id"], admin_headers), SUGGESTED, 0.70)


def test_new_ticket_stays_below_threshold_when_the_setting_falls(
    client: TestClient,
    admin_headers: dict[str, str],
    fake_category_model,
    monkeypatch: pytest.MonkeyPatch,
    unexplained,
) -> None:
    _set_threshold(monkeypatch, 0.90)
    fake_category_model("REFUND", 0.80)
    ticket = _create(client, admin_headers)
    unexplained()

    assert (ticket["ai_suggestion"]["status"], ticket["ai_suggestion"]["min_confidence"]) == (
        NO_CONFIDENT_SUGGESTION,
        0.90,
    )

    _set_threshold(monkeypatch, 0.70)

    _assert_seen(_suggestion_seen(client, ticket["id"], admin_headers), NO_CONFIDENT_SUGGESTION, 0.90)


def test_score_exactly_at_a_custom_threshold_is_suggested(
    client: TestClient,
    agent_headers: dict[str, str],
    fake_category_model,
    monkeypatch: pytest.MonkeyPatch,
    unexplained,
) -> None:
    _set_threshold(monkeypatch, 0.90)
    fake_category_model("REFUND", 0.90)
    ticket = _create(client, agent_headers)
    unexplained()
    _set_threshold(monkeypatch, 0.95)

    _assert_seen(_suggestion_seen(client, ticket["id"], agent_headers), SUGGESTED, 0.90)


def test_historical_ticket_follows_the_current_setting(
    client: TestClient,
    admin_headers: dict[str, str],
    db_session: Session,
    fake_category_model,
    monkeypatch: pytest.MonkeyPatch,
    unexplained,
) -> None:
    fake_category_model("REFUND", 0.80)
    ticket = _create(client, admin_headers)
    unexplained()

    # A prediction stored before migration 0007: no recorded threshold.
    row = db_session.get(Ticket, ticket["id"])
    row.prediction_min_confidence = None
    db_session.commit()

    _assert_seen(_suggestion_seen(client, ticket["id"], admin_headers), SUGGESTED, 0.70)

    _set_threshold(monkeypatch, 0.90)
    _assert_seen(_suggestion_seen(client, ticket["id"], admin_headers), NO_CONFIDENT_SUGGESTION, 0.90)

    _set_threshold(monkeypatch, 0.80)
    _assert_seen(_suggestion_seen(client, ticket["id"], admin_headers), SUGGESTED, 0.80)

    # Nothing is backfilled by reading it.
    db_session.expire_all()
    assert db_session.get(Ticket, ticket["id"]).prediction_min_confidence is None


def test_customers_still_receive_no_ai_or_threshold_fields(
    client: TestClient,
    customer_headers: dict[str, str],
    fake_category_model,
) -> None:
    fake_category_model("REFUND", 0.80)
    ticket = _create(client, customer_headers)
    retrieved = client.get(f"/api/tickets/{ticket['id']}", headers=customer_headers).json()

    for body in (ticket, retrieved):
        for field in ("ai_suggestion", "prediction_min_confidence", "ai_eligibility", "predicted_category"):
            assert field not in body

    assert client.get(
        f"/api/tickets/{ticket['id']}/ai-explanation", headers=customer_headers
    ).status_code == 403


def test_staff_responses_report_threshold_and_eligibility(
    client: TestClient,
    admin_headers: dict[str, str],
    fake_category_model,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Task 8: staff responses carry the recorded threshold and eligibility.
    fake_category_model("REFUND", 0.80)
    ticket = _create(client, admin_headers)

    assert ticket["prediction_min_confidence"] == 0.70
    assert ticket["ai_eligibility"] == AI_ELIGIBILITY_SUGGESTED
    assert ticket["ai_feedback"] is None

    _set_threshold(monkeypatch, 0.90)
    retrieved = client.get(f"/api/tickets/{ticket['id']}", headers=admin_headers).json()

    # A new setting changes neither.
    assert (retrieved["prediction_min_confidence"], retrieved["ai_eligibility"]) == (0.70, "suggested")


# ---------------------------------------------------------------------------
# Analytics: the "AI Suggestions" distribution
# ---------------------------------------------------------------------------


@pytest.fixture
def cohort(db_session: Session, create_user: Callable[..., User]) -> None:
    """Two current-cohort tickets and two historical ones, all scoring 0.80."""

    creator = create_user(email="creator@example.test", role="customer")

    for category, stored in (("REFUND", 0.70), ("PAYMENT", 0.90), ("ACCOUNT", None), ("ORDER", None)):
        create_ticket(
            db_session,
            creator=creator,
            title="A ticket",
            description="Some text.",
            predicted_category=category,
            prediction_confidence=0.80,
            prediction_model_version="v1" if stored is not None else None,
            prediction_min_confidence=stored,
        )

    create_ticket(db_session, creator=creator, title="No AI", description="No prediction.")


def _distribution(db: Session, current: float) -> dict[str, int]:
    return {row["category"]: row["count"] for row in get_ai_prediction_distribution(db, current)}


def test_distribution_uses_recorded_thresholds_and_the_setting_for_historical(
    db_session: Session,
    cohort: None,
) -> None:
    assert _distribution(db_session, 0.70) == {
        "REFUND": 1,
        "ACCOUNT": 1,
        "ORDER": 1,
        "No confident suggestion": 1,  # PAYMENT: 0.80 < its recorded 0.90
        "Unavailable": 1,
    }
    # A higher setting moves only the historical tickets.
    assert _distribution(db_session, 0.85) == {
        "REFUND": 1,
        "No confident suggestion": 3,
        "Unavailable": 1,
    }


def test_distribution_default_comes_from_the_setting(
    db_session: Session,
    cohort: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        analytics_service,
        "settings",
        dataclasses.replace(analytics_service.settings, ai_category_min_confidence=0.85),
    )

    counts = {row["category"]: row["count"] for row in get_ai_prediction_distribution(db_session)}

    assert counts == {"REFUND": 1, "No confident suggestion": 3, "Unavailable": 1}


def test_distribution_distrusts_an_out_of_range_recorded_threshold(
    db_session: Session,
    cohort: None,
) -> None:
    refund = db_session.query(Ticket).filter_by(predicted_category="REFUND").one()
    refund.prediction_min_confidence = 1.5  # never written by the application
    db_session.commit()

    # Treated as unknown, so judged against the setting, as describe_suggestion does.
    assert _distribution(db_session, 0.70)["REFUND"] == 1
    assert _suggestion(0.80, current=0.70, stored=1.5)["status"] == SUGGESTED
