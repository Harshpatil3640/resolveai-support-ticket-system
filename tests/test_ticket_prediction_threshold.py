"""The prediction-time suggestion threshold (Phase 13D, task 3).

``tickets.prediction_min_confidence`` records ``AI_CATEGORY_MIN_CONFIDENCE``
as it was when the ticket's prediction was stored, so whether a
prediction was a suggestion never changes with the setting. It is set
only by ticket creation, only together with a prediction, and never
through a request body. Uses conftest's in-memory database; resolveai.db
is never used.
"""

import dataclasses
import math
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

import app.api.routes.tickets as tickets_routes
from app.models import Ticket, User
from app.services.ticket_service import create_ticket


def _create(client: TestClient, headers: dict[str, str], **fields) -> dict:
    payload = {"title": "Card payment failed", "description": "My card was declined."}
    payload.update(fields)
    response = client.post("/api/tickets", json=payload, headers=headers)

    assert response.status_code == 201, response.text

    return response.json()


def _stored(db: Session, ticket_id: int) -> Ticket:
    db.expire_all()
    return db.get(Ticket, ticket_id)


def _set_threshold(monkeypatch: pytest.MonkeyPatch, value: float) -> None:
    """Run the API with AI_CATEGORY_MIN_CONFIDENCE set to ``value``."""

    monkeypatch.setattr(
        tickets_routes,
        "settings",
        dataclasses.replace(tickets_routes.settings, ai_category_min_confidence=value),
    )


def _ticket_count(db: Session) -> int:
    return db.scalar(select(func.count()).select_from(Ticket))


# ---------------------------------------------------------------------------
# Stored at creation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("score", [0.93, 0.70, 0.42])
def test_prediction_stores_the_default_threshold(
    client: TestClient,
    admin_headers: dict[str, str],
    db_session: Session,
    fake_category_model,
    score: float,
) -> None:
    # Suggested, exactly at the threshold, or below it: the threshold in
    # force is stored with every prediction.
    fake_category_model("PAYMENT", score)
    ticket = _create(client, admin_headers)
    stored = _stored(db_session, ticket["id"])

    assert tickets_routes.settings.ai_category_min_confidence == 0.70
    assert stored.prediction_min_confidence == 0.70
    assert (stored.predicted_category, stored.prediction_confidence) == ("PAYMENT", score)
    assert stored.prediction_model_version == "test-model-1"


@pytest.mark.parametrize("threshold", [0.90, 0.0, 1.0, 0.123456789])
def test_prediction_stores_the_configured_threshold_exactly(
    client: TestClient,
    admin_headers: dict[str, str],
    db_session: Session,
    fake_category_model,
    monkeypatch: pytest.MonkeyPatch,
    threshold: float,
) -> None:
    _set_threshold(monkeypatch, threshold)
    fake_category_model("REFUND", 0.95)

    ticket = _create(client, admin_headers)

    assert _stored(db_session, ticket["id"]).prediction_min_confidence == threshold


@pytest.mark.parametrize("role_headers", ["admin_headers", "agent_headers", "customer_headers"])
def test_every_role_creates_tickets_with_the_threshold(
    client: TestClient,
    db_session: Session,
    fake_category_model,
    request: pytest.FixtureRequest,
    role_headers: str,
) -> None:
    fake_category_model("ACCOUNT", 0.81)

    ticket = _create(client, request.getfixturevalue(role_headers))

    assert _stored(db_session, ticket["id"]).prediction_min_confidence == 0.70


def test_unavailable_model_stores_no_threshold(
    client: TestClient,
    admin_headers: dict[str, str],
    db_session: Session,
) -> None:
    # conftest's default: no verified model is loaded.
    ticket = _create(client, admin_headers)
    stored = _stored(db_session, ticket["id"])

    assert stored.predicted_category is None
    assert stored.prediction_confidence is None
    assert stored.prediction_model_version is None
    assert stored.prediction_min_confidence is None


def test_no_prediction_stores_no_threshold(
    client: TestClient,
    admin_headers: dict[str, str],
    db_session: Session,
    fake_category_model,
) -> None:
    fake_category_model(None)

    ticket = _create(client, admin_headers)

    assert _stored(db_session, ticket["id"]).prediction_min_confidence is None


# ---------------------------------------------------------------------------
# Never changed afterwards, never supplied by clients
# ---------------------------------------------------------------------------


def test_edits_and_a_new_setting_keep_the_stored_threshold(
    client: TestClient,
    admin_headers: dict[str, str],
    db_session: Session,
    fake_category_model,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_category_model("PAYMENT", 0.80)
    ticket = _create(client, admin_headers)

    # The setting changes after the ticket was created.
    _set_threshold(monkeypatch, 0.90)

    for change in (
        {"category": "Technical issue"},
        {"priority": "High"},
        {"title": "Card payment failed again", "description": "Declined twice now."},
        {"requester_name": "Jane"},
        {"category": None},
    ):
        response = client.patch(f"/api/tickets/{ticket['id']}", json=change, headers=admin_headers)

        assert response.status_code == 200, response.text

    stored = _stored(db_session, ticket["id"])

    assert stored.prediction_min_confidence == 0.70
    assert (stored.predicted_category, stored.prediction_confidence) == ("PAYMENT", 0.80)
    assert stored.version > 1


@pytest.mark.parametrize("role_headers", ["admin_headers", "agent_headers", "customer_headers"])
@pytest.mark.parametrize("value", [0.1, 0.99, None, "0.5"])
def test_creation_requests_cannot_supply_the_threshold(
    client: TestClient,
    db_session: Session,
    fake_category_model,
    request: pytest.FixtureRequest,
    role_headers: str,
    value: object,
) -> None:
    fake_category_model("PAYMENT", 0.95)

    response = client.post(
        "/api/tickets",
        json={
            "title": "Card payment failed",
            "description": "My card was declined.",
            "prediction_min_confidence": value,
        },
        headers=request.getfixturevalue(role_headers),
    )

    assert response.status_code == 422
    assert _ticket_count(db_session) == 0


@pytest.mark.parametrize("value", [0.1, None])
def test_update_requests_cannot_change_the_threshold(
    client: TestClient,
    admin_headers: dict[str, str],
    db_session: Session,
    fake_category_model,
    value: object,
) -> None:
    fake_category_model("PAYMENT", 0.95)
    ticket = _create(client, admin_headers)

    for body in (
        {"prediction_min_confidence": value},
        {"priority": "High", "prediction_min_confidence": value},
    ):
        response = client.patch(f"/api/tickets/{ticket['id']}", json=body, headers=admin_headers)

        assert response.status_code == 422

    stored = _stored(db_session, ticket["id"])

    assert stored.prediction_min_confidence == 0.70
    assert stored.priority == "Medium"
    assert stored.version == 1


def test_response_contracts_are_unchanged(
    client: TestClient,
    admin_headers: dict[str, str],
    customer_headers: dict[str, str],
    fake_category_model,
) -> None:
    # Staff responses report the recorded threshold (task 8); customers
    # never receive any AI field.
    fake_category_model("PAYMENT", 0.95)
    staff = _create(client, admin_headers)
    customer = _create(client, customer_headers)

    assert staff["prediction_min_confidence"] == 0.70
    assert staff["ai_suggestion"]["status"] == "suggested"
    assert staff["predicted_category"] == "PAYMENT"

    for field in (
        "prediction_min_confidence",
        "predicted_category",
        "prediction_confidence",
        "prediction_model_version",
        "ai_suggestion",
    ):
        assert field not in customer

    listed = client.get("/api/tickets", headers=customer_headers).json()

    assert all("prediction_min_confidence" not in ticket for ticket in listed)


# ---------------------------------------------------------------------------
# Service rules (ticket_service.create_ticket)
# ---------------------------------------------------------------------------


@pytest.fixture
def creator(create_user: Callable[..., User]) -> User:
    return create_user(email="creator@example.test", role="customer")


def _service_create(db: Session, creator: User, **fields) -> Ticket:
    return create_ticket(
        db,
        creator=creator,
        title="Refund not received",
        description="I want my refund.",
        **fields,
    )


def test_service_stores_a_threshold_with_its_prediction(db_session: Session, creator: User) -> None:
    ticket = _service_create(
        db_session,
        creator,
        predicted_category="REFUND",
        prediction_confidence=0.9,
        prediction_model_version="v1",
        prediction_min_confidence=0.7,
    )

    assert ticket.prediction_min_confidence == 0.7


def test_service_accepts_a_historical_prediction_without_threshold(
    db_session: Session,
    creator: User,
) -> None:
    ticket = _service_create(
        db_session,
        creator,
        predicted_category="REFUND",
        prediction_confidence=0.9,
    )

    assert ticket.prediction_min_confidence is None


@pytest.mark.parametrize(
    "prediction",
    [
        {},
        {"predicted_category": "REFUND"},
        {"prediction_confidence": 0.9},
    ],
)
def test_service_refuses_a_threshold_without_a_prediction(
    db_session: Session,
    creator: User,
    prediction: dict,
) -> None:
    with pytest.raises(ValueError, match="requires a stored prediction"):
        _service_create(db_session, creator, prediction_min_confidence=0.7, **prediction)

    assert _ticket_count(db_session) == 0


@pytest.mark.parametrize("value", [-0.01, 1.01, math.nan, math.inf, -math.inf, True, "0.7"])
def test_service_refuses_an_invalid_threshold(
    db_session: Session,
    creator: User,
    value: object,
) -> None:
    with pytest.raises(ValueError, match="from 0 to 1") as raised:
        _service_create(
            db_session,
            creator,
            predicted_category="REFUND",
            prediction_confidence=0.9,
            prediction_min_confidence=value,
        )

    # Fixed message: the submitted value is never repeated.
    assert str(value) not in str(raised.value)
    assert _ticket_count(db_session) == 0
