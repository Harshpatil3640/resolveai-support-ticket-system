"""AI suggestion review API and staff response fields (Phase 13D, task 8).

POST/GET /api/tickets/{id}/ai-feedback, the staff ticket fields
``prediction_min_confidence``, ``ai_eligibility`` and ``ai_feedback``,
the ``ticket.ai_feedback`` audit record and batched review loading.
Uses conftest's in-memory database and FakeCategoryModel; resolveai.db is
never used.
"""

import logging
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.core.audit_logging import AUDIT_LOGGER_NAME
from app.models import Ticket, TicketAIFeedback, User
from app.services import ticket_workflow


SECRET_CATEGORY = "Secret-Free-Text 42 <b>x</b>"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _url(ticket_id: int) -> str:
    return f"/api/tickets/{ticket_id}/ai-feedback"


def _create(client: TestClient, headers: dict[str, str], **fields) -> dict:
    payload = {"title": "Refund not received", "description": "I want my refund."}
    payload.update(fields)
    response = client.post("/api/tickets", json=payload, headers=headers)

    assert response.status_code == 201, response.text

    return response.json()


def _assign(client: TestClient, ticket: dict, agent_id: int, admin_headers: dict) -> dict:
    response = client.put(
        f"/api/tickets/{ticket['id']}/assignment",
        json={"assigned_to_user_id": agent_id, "expected_version": ticket["version"]},
        headers=admin_headers,
    )

    assert response.status_code == 200, response.text

    return response.json()


def _post(client, ticket_id, headers, *, version, decision="accepted", category=None):
    body = {"decision": decision, "expected_version": version}

    if category is not None:
        body["corrected_category"] = category

    return client.post(_url(ticket_id), json=body, headers=headers)


def _rows(db: Session, ticket_id: int) -> int:
    db.expire_all()
    return db.scalar(select(func.count()).select_from(TicketAIFeedback).where(TicketAIFeedback.ticket_id == ticket_id))


@pytest.fixture
def ticket(client, customer_headers, admin_headers, agent_user, fake_category_model) -> dict:
    """A customer's ticket with a REFUND suggestion (0.95, recorded 0.70),
    assigned to the agent."""

    fake_category_model("REFUND", 0.95)
    created = _create(client, customer_headers)
    staff_view = client.get(f"/api/tickets/{created['id']}", headers=admin_headers).json()

    return _assign(client, staff_view, agent_user.id, admin_headers)


@pytest.fixture
def ticket_audit():
    records: list[dict] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if hasattr(record, "ticket_action"):
                records.append(record.ticket_action)

    handler = _Collect()
    audit_logger = logging.getLogger(AUDIT_LOGGER_NAME)
    audit_logger.addHandler(handler)

    yield records

    audit_logger.removeHandler(handler)


@pytest.fixture
def other_agent_headers(create_user: Callable[..., User], login_headers) -> dict[str, str]:
    create_user(email="other.agent@example.test", role="agent")
    return login_headers("other.agent@example.test")


# ---------------------------------------------------------------------------
# POST: accept, correct, repeat, change
# ---------------------------------------------------------------------------


def test_assigned_agent_accepts(client, agent_headers, agent_user, ticket, db_session) -> None:
    response = _post(client, ticket["id"], agent_headers, version=ticket["version"])

    assert response.status_code == 200, response.text
    body = response.json()

    assert body["category"] == "REFUND"
    assert body["version"] == ticket["version"] + 1
    assert body["predicted_category"] == "REFUND"
    assert body["prediction_confidence"] == 0.95
    assert body["ai_eligibility"] == "suggested"
    assert body["ai_feedback"] == {
        "decision": "accepted",
        "resulting_category": "REFUND",
        "corrected_category": None,
        "reviewer": {"id": agent_user.id, "name": agent_user.name},
        "reviewed_at": body["ai_feedback"]["reviewed_at"],
        "review_count": 1,
        "prediction_check": "matched_current_model",
        "category_differs_from_review": False,
    }
    assert _rows(db_session, ticket["id"]) == 1


def test_admin_corrects_outside_the_model_labels(client, admin_headers, admin_user, ticket) -> None:
    response = _post(
        client, ticket["id"], admin_headers, version=ticket["version"],
        decision="corrected", category="  Technical issue ",
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["category"] == "Technical issue"
    assert body["ai_feedback"]["decision"] == "corrected"
    assert body["ai_feedback"]["corrected_category"] == "Technical issue"
    assert body["ai_feedback"]["reviewer"]["id"] == admin_user.id

    history = client.get(_url(ticket["id"]), headers=admin_headers).json()
    assert history[0]["corrected_to_model_label"] is False


def test_identical_repeat_changes_nothing(client, agent_headers, ticket, db_session, ticket_audit) -> None:
    first = _post(client, ticket["id"], agent_headers, version=ticket["version"]).json()
    repeat = _post(client, ticket["id"], agent_headers, version=first["version"])

    assert repeat.status_code == 200
    assert repeat.json()["version"] == first["version"]
    assert repeat.json()["ai_feedback"]["review_count"] == 1
    assert _rows(db_session, ticket["id"]) == 1
    # Only the real review is audited.
    assert [record["action"] for record in ticket_audit if record["action"] == "ticket.ai_feedback"] == [
        "ticket.ai_feedback"
    ]


def test_changed_review_keeps_history(client, agent_headers, admin_headers, ticket) -> None:
    first = _post(client, ticket["id"], agent_headers, version=ticket["version"]).json()
    second = _post(
        client, ticket["id"], agent_headers, version=first["version"],
        decision="corrected", category="payment",
    ).json()

    assert second["category"] == "payment"
    assert second["ai_feedback"]["review_count"] == 2

    history = client.get(_url(ticket["id"]), headers=admin_headers).json()

    assert [review["decision"] for review in history] == ["corrected", "accepted"]
    assert history[0]["id"] > history[1]["id"]
    assert history[0]["corrected_to_model_label"] is True  # PAYMENT, case-insensitive
    assert history[0]["resulting_category"] == "payment"
    assert history[1]["resulting_category"] == "REFUND"


# ---------------------------------------------------------------------------
# Error mapping
# ---------------------------------------------------------------------------


def test_unauthenticated_is_401(client, ticket) -> None:
    assert _post(client, ticket["id"], {}, version=ticket["version"]).status_code == 401
    assert client.get(_url(ticket["id"])).status_code == 401


def test_customer_is_403_even_for_their_own_ticket(client, customer_headers, ticket, db_session) -> None:
    assert _post(client, ticket["id"], customer_headers, version=ticket["version"]).status_code == 403
    assert client.get(_url(ticket["id"]), headers=customer_headers).status_code == 403
    # 403 before the ticket is looked up: unknown tickets give the same answer.
    assert client.get(_url(99999), headers=customer_headers).status_code == 403
    assert _rows(db_session, ticket["id"]) == 0


def test_unassigned_agent_is_403(client, other_agent_headers, ticket, db_session) -> None:
    response = _post(client, ticket["id"], other_agent_headers, version=ticket["version"])

    assert response.status_code == 403
    assert _rows(db_session, ticket["id"]) == 0
    # Any staff member may read the history.
    assert client.get(_url(ticket["id"]), headers=other_agent_headers).status_code == 200


def test_inactive_user_is_refused(client, agent_headers, agent_user, ticket, db_session) -> None:
    agent_user.is_active = False
    db_session.commit()

    response = _post(client, ticket["id"], agent_headers, version=ticket["version"])

    assert response.status_code in (401, 403)
    assert _rows(db_session, ticket["id"]) == 0


def test_unknown_ticket_is_404(client, admin_headers) -> None:
    assert _post(client, 99999, admin_headers, version=1).status_code == 404
    assert client.get(_url(99999), headers=admin_headers).status_code == 404


def test_stale_version_is_409(client, agent_headers, ticket, db_session) -> None:
    response = _post(client, ticket["id"], agent_headers, version=ticket["version"] - 1)

    assert response.status_code == 409
    assert response.json()["detail"] == "The ticket was changed by someone else. Reload and try again."
    assert _rows(db_session, ticket["id"]) == 0


def test_below_threshold_is_409(client, customer_headers, admin_headers, fake_category_model) -> None:
    fake_category_model("REFUND", 0.40)
    created = _create(client, customer_headers)
    staff_view = client.get(f"/api/tickets/{created['id']}", headers=admin_headers).json()

    assert staff_view["ai_eligibility"] == "below_threshold"

    response = _post(client, created["id"], admin_headers, version=staff_view["version"])

    assert response.status_code == 409
    assert response.json()["detail"] == "This ticket has no AI suggestion to review."


def test_no_prediction_is_409(client, customer_headers, admin_headers) -> None:
    created = _create(client, customer_headers)  # model unavailable (conftest)
    staff_view = client.get(f"/api/tickets/{created['id']}", headers=admin_headers).json()

    assert (staff_view["ai_eligibility"], staff_view["prediction_min_confidence"]) == ("no_prediction", None)
    assert _post(client, created["id"], admin_headers, version=staff_view["version"]).status_code == 409


def test_historical_ticket_is_reviewable_while_suggested(client, admin_headers, ticket, db_session) -> None:
    row = db_session.get(Ticket, ticket["id"])
    row.prediction_min_confidence = None  # stored before migration 0007
    db_session.commit()

    staff_view = client.get(f"/api/tickets/{ticket['id']}", headers=admin_headers).json()
    assert (staff_view["ai_eligibility"], staff_view["prediction_min_confidence"]) == ("historical", None)

    response = _post(client, ticket["id"], admin_headers, version=staff_view["version"])

    assert response.status_code == 200
    history = client.get(_url(ticket["id"]), headers=admin_headers).json()
    assert history[0]["prediction_min_confidence"] is None
    assert history[0]["review_min_confidence"] == 0.70


@pytest.mark.parametrize(
    "body",
    [
        {"decision": "corrected", "expected_version": 2},
        {"decision": "accepted", "corrected_category": "PAYMENT", "expected_version": 2},
        {"decision": "corrected", "corrected_category": "   ", "expected_version": 2},
        {"decision": "corrected", "corrected_category": "x" * 101, "expected_version": 2},
        {"decision": "corrected", "corrected_category": "bad\u0000text", "expected_version": 2},
        {"decision": "rejected", "expected_version": 2},
        {"decision": "accepted"},
        {"decision": "accepted", "expected_version": "2"},
        {"decision": "accepted", "expected_version": 2, "prediction_min_confidence": 0.1},
    ],
)
def test_invalid_bodies_are_422(client, agent_headers, ticket, db_session, body) -> None:
    response = client.post(_url(ticket["id"]), json=body, headers=agent_headers)

    assert response.status_code == 422
    assert _rows(db_session, ticket["id"]) == 0


@pytest.mark.parametrize("category", ["REFUND", "refund", " Refund "])
def test_correction_equal_to_the_suggestion_is_422(client, agent_headers, ticket, category) -> None:
    response = _post(
        client, ticket["id"], agent_headers, version=ticket["version"], decision="corrected", category=category
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "A correction must differ from the AI suggestion. Accept it instead."


def test_labels_unavailable_is_503(client, agent_headers, ticket, no_category_model, db_session) -> None:
    from app.main import app

    # conftest's real CategoryModel with neither artifact nor manifest.
    app.state.category_model = no_category_model

    corrected = _post(
        client, ticket["id"], agent_headers, version=ticket["version"], decision="corrected", category="PAYMENT"
    )

    assert corrected.status_code == 503
    assert corrected.json()["detail"] == "AI review is currently unavailable."
    assert _rows(db_session, ticket["id"]) == 0

    # Accepting needs no labels.
    accepted = _post(client, ticket["id"], agent_headers, version=ticket["version"])
    assert accepted.status_code == 200
    assert accepted.json()["ai_feedback"]["prediction_check"] == "model_unavailable"


def test_database_errors_are_not_reported_as_conflicts(client, agent_headers, ticket, monkeypatch) -> None:
    def locked(*args, **kwargs):
        raise OperationalError("BEGIN IMMEDIATE", {}, Exception("database is locked"))

    monkeypatch.setattr(ticket_workflow, "_begin_serialised_change", locked)

    response = _post(client, ticket["id"], agent_headers, version=ticket["version"])

    assert response.status_code == 500
    assert "locked" not in response.text


# ---------------------------------------------------------------------------
# GET history and reviewer privacy
# ---------------------------------------------------------------------------


def test_history_is_newest_first_with_reviewer_id_and_name_only(
    client, agent_headers, admin_headers, agent_user, admin_user, ticket
) -> None:
    first = _post(client, ticket["id"], agent_headers, version=ticket["version"]).json()
    second = _post(client, ticket["id"], admin_headers, version=first["version"],
                   decision="corrected", category="Billing").json()
    _post(client, ticket["id"], agent_headers, version=second["version"])

    history = client.get(_url(ticket["id"]), headers=agent_headers)

    assert history.status_code == 200
    body = history.json()
    assert [review["reviewer"]["id"] for review in body] == [agent_user.id, admin_user.id, agent_user.id]
    assert [review["decision"] for review in body] == ["accepted", "corrected", "accepted"]
    assert sorted((r["id"] for r in body), reverse=True) == [r["id"] for r in body]

    for review in body:
        assert set(review["reviewer"]) == {"id", "name"}
        assert set(review) == {
            "id", "decision", "resulting_category", "corrected_category", "corrected_to_model_label",
            "predicted_category", "prediction_confidence", "prediction_model_version",
            "prediction_min_confidence", "review_min_confidence", "prediction_check", "reviewer", "created_at",
        }

    for secret in (agent_user.email, admin_user.email, agent_user.password_hash, "password"):
        assert secret not in history.text


def test_history_of_an_unreviewed_ticket_is_empty(client, admin_headers, ticket) -> None:
    assert client.get(_url(ticket["id"]), headers=admin_headers).json() == []


# ---------------------------------------------------------------------------
# Staff and customer responses
# ---------------------------------------------------------------------------

AI_INTERNAL_FIELDS = (
    "predicted_category", "prediction_confidence", "prediction_model_version",
    "prediction_min_confidence", "ai_suggestion", "ai_eligibility", "ai_feedback",
    "assignee", "assigned_to_user_id", "version",
)


def test_staff_detail_and_list_report_the_review(client, agent_headers, admin_headers, ticket) -> None:
    _post(client, ticket["id"], agent_headers, version=ticket["version"], decision="corrected", category="Billing")

    detail = client.get(f"/api/tickets/{ticket['id']}", headers=admin_headers).json()
    listed = [t for t in client.get("/api/tickets", headers=admin_headers).json() if t["id"] == ticket["id"]][0]

    for body in (detail, listed):
        assert body["prediction_min_confidence"] == 0.70
        assert body["ai_eligibility"] == "suggested"
        assert body["ai_feedback"]["resulting_category"] == "Billing"
        assert body["ai_feedback"]["review_count"] == 1
        assert body["ai_feedback"]["category_differs_from_review"] is False


def test_customer_detail_and_list_contain_no_ai_or_review_data(
    client, agent_headers, customer_headers, ticket, agent_user
) -> None:
    _post(client, ticket["id"], agent_headers, version=ticket["version"], decision="corrected",
          category=SECRET_CATEGORY)

    detail = client.get(f"/api/tickets/{ticket['id']}", headers=customer_headers)
    listed = client.get("/api/tickets", headers=customer_headers)

    for body in (detail.json(), *listed.json()):
        for field in AI_INTERNAL_FIELDS:
            assert field not in body, field

    for response in (detail, listed):
        assert agent_user.name not in response.text
        assert "reviewer" not in response.text
        assert "corrected" not in response.text


@pytest.mark.parametrize(
    ("final_category", "differs"),
    [
        ("Billing", False),
        ("  billing ", False),  # case and surrounding whitespace ignored
        ("BILLING", False),
        ("Billing issue", True),
        (None, True),
    ],
)
def test_category_differs_from_review(client, agent_headers, admin_headers, ticket, final_category, differs) -> None:
    reviewed = _post(client, ticket["id"], agent_headers, version=ticket["version"],
                     decision="corrected", category="Billing").json()

    edited = client.patch(
        f"/api/tickets/{ticket['id']}",
        json={"category": final_category, "priority": "High", "expected_version": reviewed["version"]},
        headers=admin_headers,
    )

    assert edited.status_code == 200, edited.text
    assert edited.json()["ai_feedback"]["category_differs_from_review"] is differs


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def test_review_is_audited_without_free_text(client, agent_headers, agent_user, ticket, ticket_audit, caplog) -> None:
    with caplog.at_level(logging.DEBUG):
        _post(client, ticket["id"], agent_headers, version=ticket["version"], decision="corrected",
              category=SECRET_CATEGORY)

    [record] = [r for r in ticket_audit if r["action"] == "ticket.ai_feedback"]

    assert record == {
        "action": "ticket.ai_feedback",
        "actor_id": agent_user.id,
        "ticket_id": ticket["id"],
        "decision": "corrected",
        "model_version": "test-model-1",
    }
    assert "Secret-Free-Text" not in caplog.text
    assert "refund" not in caplog.text.lower()


def test_failed_review_is_not_audited(client, agent_headers, ticket, ticket_audit) -> None:
    _post(client, ticket["id"], agent_headers, version=ticket["version"] - 1)

    assert not [r for r in ticket_audit if r["action"] == "ticket.ai_feedback"]


def test_audit_helper_refuses_free_text_values() -> None:
    from app.core import audit_logging

    collected: list[dict] = []

    class _Collect(logging.Handler):
        def emit(self, record):
            collected.append(record.ticket_action)

    handler = _Collect()
    audit_logger = logging.getLogger(AUDIT_LOGGER_NAME)
    audit_logger.addHandler(handler)
    try:
        audit_logging.log_ticket_ai_feedback(
            actor_id=1, ticket_id=2, decision="Technical issue", model_version="free text <b>"
        )
        audit_logging.log_ticket_ai_feedback(actor_id=1, ticket_id=2, decision="accepted", model_version=None)
    finally:
        audit_logger.removeHandler(handler)

    assert collected[0]["decision"] == "unrecognised"
    assert collected[0]["model_version"] == "unrecognised"
    assert collected[1]["model_version"] is None


# ---------------------------------------------------------------------------
# Batched loading
# ---------------------------------------------------------------------------


def _feedback_queries(db: Session, run) -> list[str]:
    statements: list[str] = []
    engine = db.get_bind()

    def count(conn, cursor, statement, *args):
        if "ticket_ai_feedback" in statement:
            statements.append(statement)

    event.listen(engine, "before_cursor_execute", count)
    try:
        run()
    finally:
        event.remove(engine, "before_cursor_execute", count)

    return statements


@pytest.mark.parametrize("page_size", [1, 5, 20])
def test_list_loads_reviews_with_one_query_whatever_the_page_size(
    client, admin_headers, customer_headers, fake_category_model, db_session, page_size
) -> None:
    fake_category_model("REFUND", 0.95)

    for _ in range(page_size):
        created = _create(client, customer_headers)
        staff_view = client.get(f"/api/tickets/{created['id']}", headers=admin_headers).json()
        _post(client, created["id"], admin_headers, version=staff_view["version"])

    queries = _feedback_queries(
        db_session,
        lambda: client.get(f"/api/tickets?limit={page_size}", headers=admin_headers).json(),
    )

    assert len(queries) == 1
    # The current review and the count, never full histories per ticket.
    assert "max(" in queries[0].lower() and "count(" in queries[0].lower()


def test_customer_list_never_queries_reviews(client, customer_headers, ticket, db_session) -> None:
    assert _feedback_queries(db_session, lambda: client.get("/api/tickets", headers=customer_headers)) == []


def test_list_pagination_and_order_are_unchanged(client, admin_headers, customer_headers, fake_category_model) -> None:
    fake_category_model("REFUND", 0.95)
    ids = [_create(client, customer_headers)["id"] for _ in range(5)]

    first = client.get("/api/tickets?limit=2", headers=admin_headers)
    second = client.get("/api/tickets?limit=2&skip=2", headers=admin_headers)

    assert first.headers["X-Total-Count"] == "5"
    assert [t["id"] for t in first.json()] + [t["id"] for t in second.json()] == sorted(ids, reverse=True)[:4]


def test_review_does_not_touch_the_prediction(client, agent_headers, ticket, db_session) -> None:
    before = db_session.execute(
        text("SELECT predicted_category, prediction_confidence, prediction_model_version, "
             "prediction_min_confidence FROM tickets WHERE id = :id"), {"id": ticket["id"]}
    ).one()

    _post(client, ticket["id"], agent_headers, version=ticket["version"], decision="corrected", category="Billing")

    after = db_session.execute(
        text("SELECT predicted_category, prediction_confidence, prediction_model_version, "
             "prediction_min_confidence FROM tickets WHERE id = :id"), {"id": ticket["id"]}
    ).one()

    assert tuple(after) == tuple(before) == ("REFUND", 0.95, "test-model-1", 0.70)
