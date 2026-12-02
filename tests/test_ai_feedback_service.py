"""AI suggestion reviews: record_ai_feedback_with_result and list_ai_feedback.

Phase 13D, task 6. Uses conftest's in-memory database and a real,
manifest-verified CategoryModel loading a small fitted pipeline, so the
recorded prediction checks are genuine. resolveai.db is never used.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import joblib
import pytest
from sqlalchemy import event, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.ml.predictor import MANIFEST_PATH, MODEL_PATH, CategoryModel
from app.models import Ticket, TicketAIFeedback, User
from app.services import ticket_workflow
from app.services.ticket_workflow import (
    AIFeedbackNotReviewableError,
    AIFeedbackUnavailableError,
    InvalidAIFeedbackError,
    InvalidTicketTextError,
    TicketNotFoundError,
    TicketPermissionError,
    TicketVersionConflictError,
    list_ai_feedback,
    record_ai_feedback,
    record_ai_feedback_with_result,
    resulting_category,
)


LABELS = ["ACCOUNT", "PAYMENT", "REFUND"]
VERSION = "tiny-review-1"
TITLE = "Refund not received"
DESCRIPTION = "I want a refund for my order"

# Test fixture sentences (not application training data).
TRAINING = [
    ("I cannot log in to my account", "ACCOUNT"),
    ("reset the password of my account", "ACCOUNT"),
    ("change my account email address", "ACCOUNT"),
    ("my card payment was declined", "PAYMENT"),
    ("the payment failed at checkout", "PAYMENT"),
    ("I was charged twice for one payment", "PAYMENT"),
    ("I want a refund for my order", "REFUND"),
    ("where is my refund", "REFUND"),
    ("my refund has not arrived yet", "REFUND"),
]


def _write_model(directory: Path, model_object, *, version: str = VERSION, write_model: bool = True):
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / MODEL_PATH.name
    joblib.dump(model_object, model_path)
    manifest = {
        "manifest_schema_version": 1,
        "model_version": version,
        "artifact": {
            "file": MODEL_PATH.name,
            "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        },
        "labels": LABELS,
    }
    manifest_path = directory / MANIFEST_PATH.name
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    if not write_model:
        model_path.unlink()

    return CategoryModel(model_path=model_path, manifest_path=manifest_path)


@pytest.fixture(scope="module")
def pipeline() -> Pipeline:
    texts, labels = zip(*TRAINING)

    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ("classifier", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    ).fit(list(texts), list(labels))


@pytest.fixture
def model(tmp_path: Path, pipeline: Pipeline) -> CategoryModel:
    loaded = _write_model(tmp_path / "model", pipeline)

    assert loaded.load().available

    return loaded


@pytest.fixture
def world(
    db_session: Session,
    create_user: Callable[..., User],
    model: CategoryModel,
) -> SimpleNamespace:
    """Users, and a factory for predicted tickets assigned to the agent."""

    admin = create_user(email="admin@example.test", role="admin", name="Admin Person")
    agent = create_user(email="agent@example.test", role="agent", name="Agent Person")
    other_agent = create_user(email="other@example.test", role="agent")
    customer = create_user(email="customer@example.test", role="customer")
    prediction = model.predict(title=TITLE, description=DESCRIPTION)

    def ticket(**overrides) -> Ticket:
        values = {
            "title": TITLE,
            "description": DESCRIPTION,
            "creator": customer,
            "assigned_to_user_id": agent.id,
            "status": "In Progress",
            "predicted_category": prediction.category,
            "prediction_confidence": prediction.score,
            "prediction_model_version": prediction.model_version,
            "prediction_min_confidence": round(prediction.score, 2) - 0.01,
        }
        values.update(overrides)
        created = Ticket(**values)
        db_session.add(created)
        db_session.commit()
        db_session.refresh(created)
        return created

    return SimpleNamespace(
        db=db_session,
        model=model,
        admin=admin,
        agent=agent,
        other_agent=other_agent,
        customer=customer,
        prediction=prediction,
        ticket=ticket,
    )


def _review(world, ticket: Ticket, *, actor=None, decision="accepted", category=None,
            version=None, current=0.7, model=None):
    return record_ai_feedback_with_result(
        world.db,
        actor_id=(actor or world.agent).id,
        ticket_id=ticket.id,
        decision=decision,
        corrected_category=category,
        expected_version=ticket.version if version is None else version,
        category_model=world.model if model is None else model,
        current_min_confidence=current,
    )


def _snapshot(db: Session, ticket_id: int) -> tuple:
    db.expire_all()
    row = db.get(Ticket, ticket_id)

    return (
        row.category,
        row.version,
        row.predicted_category,
        row.prediction_confidence,
        row.prediction_model_version,
        row.prediction_min_confidence,
        db.scalar(select(func.count()).select_from(TicketAIFeedback).where(TicketAIFeedback.ticket_id == ticket_id)),
    )


# ---------------------------------------------------------------------------
# Accept and correct
# ---------------------------------------------------------------------------


def test_accepting_sets_the_category_and_records_the_review(world) -> None:
    ticket = world.ticket(category="Technical issue")

    result = _review(world, ticket)

    assert result.changed is True
    assert result.resulting_category == world.prediction.category
    assert result.ticket.category == world.prediction.category
    assert result.ticket.version == 2
    review = result.feedback
    assert review.id is not None
    assert (review.ticket_id, review.reviewer_user_id, review.decision) == (ticket.id, world.agent.id, "accepted")
    assert review.corrected_category is None and review.corrected_to_model_label is None
    assert review.predicted_category == world.prediction.category
    assert review.prediction_confidence == world.prediction.score
    assert review.prediction_model_version == VERSION
    assert review.prediction_min_confidence == ticket.prediction_min_confidence
    assert review.review_min_confidence == 0.7
    assert review.prediction_check == "matched_current_model"
    assert review.created_at is not None
    assert resulting_category(review) == world.prediction.category


def test_prediction_fields_are_never_changed(world) -> None:
    ticket = world.ticket()
    before = _snapshot(world.db, ticket.id)

    _review(world, ticket, decision="corrected", category="PAYMENT")
    after = _snapshot(world.db, ticket.id)

    assert after[0] == "PAYMENT" and after[1] == before[1] + 1
    assert after[2:6] == before[2:6]


@pytest.mark.parametrize(
    ("supplied", "stored", "is_label"),
    [
        ("PAYMENT", "PAYMENT", True),
        ("payment", "payment", True),  # case-insensitive label match, kept as typed
        ("  Account ", "Account", True),  # surrounding whitespace removed
        ("Technical issue", "Technical issue", False),
        ("VPN / network", "VPN / network", False),
        ("PAYMENTS", "PAYMENTS", False),
    ],
)
def test_corrections_inside_and_outside_the_model_labels(world, supplied, stored, is_label) -> None:
    ticket = world.ticket()

    result = _review(world, ticket, decision="corrected", category=supplied)

    assert result.ticket.category == stored
    assert result.resulting_category == stored
    assert result.feedback.corrected_category == stored
    assert result.feedback.corrected_to_model_label is is_label


def test_admin_can_review_any_ticket(world) -> None:
    ticket = world.ticket(assigned_to_user_id=None, status="Open")

    result = _review(world, ticket, actor=world.admin)

    assert result.feedback.reviewer_user_id == world.admin.id


def test_record_ai_feedback_returns_the_ticket(world) -> None:
    ticket = world.ticket()

    returned = record_ai_feedback(
        world.db,
        actor_id=world.agent.id,
        ticket_id=ticket.id,
        decision="accepted",
        corrected_category=None,
        expected_version=1,
        category_model=world.model,
        current_min_confidence=0.7,
    )

    assert isinstance(returned, Ticket) and returned.version == 2


# ---------------------------------------------------------------------------
# Permissions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("who", ["other_agent", "customer", "inactive_admin", "inactive_agent", "unknown"])
def test_only_active_admins_and_the_assigned_agent_may_review(world, who: str) -> None:
    ticket = world.ticket()

    if who == "inactive_admin":
        world.admin.is_active = False
        world.db.commit()
        actor = world.admin
    elif who == "inactive_agent":
        world.agent.is_active = False
        world.db.commit()
        actor = world.agent
    elif who == "unknown":
        actor = SimpleNamespace(id=9999)
    else:
        actor = getattr(world, who)

    before = _snapshot(world.db, ticket.id)

    with pytest.raises(TicketPermissionError):
        _review(world, ticket, actor=actor)

    assert _snapshot(world.db, ticket.id) == before


def test_unknown_ticket(world) -> None:
    with pytest.raises(TicketNotFoundError):
        _review(world, SimpleNamespace(id=9999, version=1), actor=world.admin)


# ---------------------------------------------------------------------------
# Eligibility (Task 5 helpers)
# ---------------------------------------------------------------------------


def test_below_threshold_prediction_cannot_be_reviewed(world) -> None:
    ticket = world.ticket(prediction_min_confidence=0.99)

    with pytest.raises(AIFeedbackNotReviewableError, match="no AI suggestion to review"):
        _review(world, ticket, current=0.1)

    assert _snapshot(world.db, ticket.id)[1] == 1


def test_ticket_without_a_prediction_cannot_be_reviewed(world) -> None:
    ticket = world.ticket(
        predicted_category=None,
        prediction_confidence=None,
        prediction_model_version=None,
        prediction_min_confidence=None,
    )

    with pytest.raises(AIFeedbackNotReviewableError):
        _review(world, ticket)


def test_stored_threshold_is_used_not_the_current_setting(world) -> None:
    # Recorded at 0.10: a suggestion, whatever the setting is now.
    ticket = world.ticket(prediction_min_confidence=0.10)

    result = _review(world, ticket, current=0.99)

    assert result.feedback.prediction_min_confidence == 0.10
    assert result.feedback.review_min_confidence == 0.99


def test_historical_prediction_is_reviewable_while_currently_suggested(world) -> None:
    ticket = world.ticket(prediction_min_confidence=None)

    result = _review(world, ticket, current=0.1)

    # Never inferred: the prediction-time threshold stays unknown.
    assert result.feedback.prediction_min_confidence is None
    assert result.feedback.review_min_confidence == 0.1
    assert _snapshot(world.db, ticket.id)[5] is None


def test_historical_prediction_not_currently_suggested_cannot_be_reviewed(world) -> None:
    ticket = world.ticket(prediction_min_confidence=None)

    with pytest.raises(AIFeedbackNotReviewableError):
        _review(world, ticket, current=0.999)


# ---------------------------------------------------------------------------
# Invalid requests: nothing is written
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("decision", "category", "error"),
    [
        ("accepted", "PAYMENT", InvalidAIFeedbackError),
        ("corrected", None, InvalidAIFeedbackError),
        ("corrected", "", InvalidAIFeedbackError),
        ("corrected", "    ", InvalidAIFeedbackError),
        ("corrected", "x" * 101, InvalidAIFeedbackError),
        ("corrected", 42, InvalidAIFeedbackError),
        ("corrected", "Bad\x00category", InvalidTicketTextError),
        ("rejected", None, InvalidAIFeedbackError),
        ("ACCEPTED", None, InvalidAIFeedbackError),
        (None, None, InvalidAIFeedbackError),
    ],
)
def test_invalid_requests_write_nothing(world, decision, category, error) -> None:
    ticket = world.ticket()
    before = _snapshot(world.db, ticket.id)

    with pytest.raises(error):
        _review(world, ticket, decision=decision, category=category)

    assert _snapshot(world.db, ticket.id) == before


def test_category_of_exactly_100_characters_is_accepted(world) -> None:
    ticket = world.ticket()

    result = _review(world, ticket, decision="corrected", category="y" * 100)

    assert len(result.ticket.category) == 100


@pytest.mark.parametrize("variant", ["REFUND", "refund", "  Refund  ", "rEfUnD"])
def test_correction_equal_to_the_prediction_is_refused(world, variant: str) -> None:
    ticket = world.ticket()

    assert world.prediction.category == "REFUND"

    with pytest.raises(InvalidAIFeedbackError, match="Accept it instead"):
        _review(world, ticket, decision="corrected", category=variant)

    assert _snapshot(world.db, ticket.id)[1] == 1


@pytest.mark.parametrize("version", [True, "1", 1.0, None])
def test_expected_version_must_be_an_integer(world, version) -> None:
    ticket = world.ticket()

    with pytest.raises(TypeError):
        record_ai_feedback_with_result(
            world.db, actor_id=world.agent.id, ticket_id=ticket.id, decision="accepted",
            corrected_category=None, expected_version=version, category_model=world.model,
            current_min_confidence=0.7,
        )


@pytest.mark.parametrize("current", [1.5, -0.1, float("nan"), None, True])
def test_current_threshold_must_be_valid(world, current) -> None:
    ticket = world.ticket()

    with pytest.raises(ValueError, match="current threshold"):
        _review(world, ticket, current=current)


def test_stale_version_is_a_conflict_and_writes_nothing(world) -> None:
    ticket = world.ticket()
    ticket.priority = "High"
    world.db.commit()  # version 2
    before = _snapshot(world.db, ticket.id)

    with pytest.raises(TicketVersionConflictError):
        _review(world, ticket, version=1)

    assert _snapshot(world.db, ticket.id) == before


# ---------------------------------------------------------------------------
# Idempotency and changed decisions
# ---------------------------------------------------------------------------


def test_identical_repeat_writes_nothing(world) -> None:
    ticket = world.ticket()
    first = _review(world, ticket)
    before = _snapshot(world.db, ticket.id)

    repeat = _review(world, ticket, version=2)

    assert repeat.changed is False
    assert repeat.feedback.id == first.feedback.id
    assert repeat.ticket.version == 2
    assert _snapshot(world.db, ticket.id) == before


def test_repeat_with_the_old_version_is_a_conflict(world) -> None:
    ticket = world.ticket()
    _review(world, ticket)

    with pytest.raises(TicketVersionConflictError):
        _review(world, ticket, version=1)

    assert _snapshot(world.db, ticket.id)[1] == 2
    assert _snapshot(world.db, ticket.id)[6] == 1


def test_changed_decisions_append_and_keep_history(world) -> None:
    ticket = world.ticket()

    first = _review(world, ticket)
    second = _review(world, ticket, decision="corrected", category="Technical issue", version=2)
    same = _review(world, ticket, decision="corrected", category="  Technical issue ", version=3)
    third = _review(world, ticket, decision="corrected", category="technical issue", version=3)
    fourth = _review(world, ticket, actor=world.admin, version=4)

    assert [r.changed for r in (first, second, same, third, fourth)] == [True, True, False, True, True]
    assert same.feedback.id == second.feedback.id

    history = list_ai_feedback(world.db, ticket.id)

    assert [r.id for r in history] == [fourth.feedback.id, third.feedback.id, second.feedback.id, first.feedback.id]
    assert [r.decision for r in history] == ["accepted", "corrected", "corrected", "accepted"]
    # Earlier rows are intact.
    assert history[2].corrected_category == "Technical issue"
    assert _snapshot(world.db, ticket.id)[:2] == (world.prediction.category, 5)


def test_accepting_an_unchanged_category_still_increments_the_version(world) -> None:
    ticket = world.ticket(category=world.prediction.category)

    result = _review(world, ticket)

    assert result.changed is True
    assert result.ticket.category == world.prediction.category
    assert _snapshot(world.db, ticket.id)[1] == 2


# ---------------------------------------------------------------------------
# Prediction checks (CategoryModel.check_prediction, stored as returned)
# ---------------------------------------------------------------------------


def test_text_that_no_longer_reproduces_the_prediction(world) -> None:
    ticket = world.ticket(description="my card payment was declined at checkout")

    assert _review(world, ticket).feedback.prediction_check == "different_current_prediction"


def test_legacy_null_model_version_is_unknown(world) -> None:
    ticket = world.ticket(prediction_model_version=None)

    assert _review(world, ticket).feedback.prediction_check == "model_version_unknown"


def test_other_model_version_is_different(world) -> None:
    ticket = world.ticket(prediction_model_version="older-model-0")

    review = _review(world, ticket).feedback

    assert review.prediction_check == "model_version_different"
    assert review.prediction_model_version == "older-model-0"


def test_unavailable_model_with_a_readable_manifest(world, tmp_path: Path, pipeline: Pipeline) -> None:
    no_artifact = _write_model(tmp_path / "manifest-only", pipeline, write_model=False)
    ticket = world.ticket()

    assert not no_artifact.load().available
    assert no_artifact.supported_labels() == tuple(LABELS)

    review = _review(world, ticket, decision="corrected", category="Payment", model=no_artifact).feedback

    assert review.prediction_check == "model_unavailable"
    assert review.corrected_to_model_label is True


def test_without_model_or_manifest_corrections_are_refused_but_acceptance_works(world, tmp_path: Path) -> None:
    nothing = CategoryModel(
        model_path=tmp_path / "none" / MODEL_PATH.name,
        manifest_path=tmp_path / "none" / MANIFEST_PATH.name,
    )
    ticket = world.ticket()
    before = _snapshot(world.db, ticket.id)

    assert nothing.supported_labels() == ()

    with pytest.raises(AIFeedbackUnavailableError):
        _review(world, ticket, decision="corrected", category="PAYMENT", model=nothing)

    assert _snapshot(world.db, ticket.id) == before
    assert _review(world, ticket, model=nothing).feedback.prediction_check == "model_unavailable"


def test_a_check_that_raises_is_recorded_as_check_failed(world) -> None:
    class Broken:
        def check_prediction(self, **_):
            raise RuntimeError("unexpected")

        def supported_labels(self):
            return tuple(LABELS)

    ticket = world.ticket()

    assert _review(world, ticket, model=Broken()).feedback.prediction_check == "check_failed"


def test_inference_failure_is_check_failed(world, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.ml import predictor

    def failing(model, text):
        raise RuntimeError("inference failed")

    ticket = world.ticket()
    monkeypatch.setattr(predictor, "_top_prediction", failing)

    assert _review(world, ticket).feedback.prediction_check == "check_failed"


# ---------------------------------------------------------------------------
# Rollback
# ---------------------------------------------------------------------------


def test_failed_feedback_insert_rolls_back_the_category_and_version(
    world,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticket = world.ticket(category="Technical issue")
    before = _snapshot(world.db, ticket.id)

    # A value the CHECK constraint refuses: the INSERT fails after the
    # conditional UPDATE has already run in the same transaction.
    monkeypatch.setattr(ticket_workflow, "_check_stored_prediction", lambda *_: "not-a-status")

    with pytest.raises(IntegrityError):
        _review(world, ticket)

    assert _snapshot(world.db, ticket.id) == before

    # The session is usable afterwards and a valid review still works.
    monkeypatch.undo()
    assert _review(world, ticket).ticket.version == 2


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


def test_history_is_newest_first_with_reviewers_in_one_extra_query(world) -> None:
    ticket = world.ticket(assigned_to_user_id=None, status="Open")
    other = world.ticket()
    reviewers = []

    for index in range(6):
        reviewer = world.admin if index % 2 == 0 else world.agent
        if reviewer is world.agent:
            ticket.assigned_to_user_id = world.agent.id
        else:
            ticket.assigned_to_user_id = None
        world.db.commit()
        world.db.refresh(ticket)
        _review(
            world, ticket, actor=reviewer,
            decision="accepted" if index % 2 == 0 else "corrected",
            category=None if index % 2 == 0 else f"Category {index}",
        )
        world.db.refresh(ticket)
        reviewers.append(reviewer.id)

    _review(world, other)
    ticket_id = ticket.id
    world.db.expire_all()

    statements: list[str] = []
    engine = world.db.get_bind()

    def count(conn, cursor, statement, *args):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", count)
    try:
        history = list_ai_feedback(world.db, ticket_id)
        names = [review.reviewer.name for review in history]
        emails = [review.reviewer.email for review in history]
    finally:
        event.remove(engine, "before_cursor_execute", count)

    assert len(statements) == 2  # the reviews, then all their reviewers
    assert [review.reviewer_user_id for review in history] == list(reversed(reviewers))
    assert [review.id for review in history] == sorted((r.id for r in history), reverse=True)
    assert all(review.ticket_id == ticket_id for review in history)
    assert set(names) == {"Admin Person", "Agent Person"}
    assert all(emails)


def test_history_of_an_unreviewed_or_missing_ticket_is_empty(world) -> None:
    ticket = world.ticket()

    assert list_ai_feedback(world.db, ticket.id) == []
    assert list_ai_feedback(world.db, 9999) == []
