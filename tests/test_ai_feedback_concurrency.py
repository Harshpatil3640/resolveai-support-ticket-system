"""Concurrent AI suggestion reviews (Phase 13D, task 6, scenarios A-D).

Every test uses a temporary SQLite FILE with one connection per thread,
following the existing workflow concurrency tests. resolveai.db is never
used.

A. Two reviews against the same version, with the serialised lock: the
   second waits, then gets a version conflict.
B. The same with the lock DISABLED: both read version 1, the first
   commits, then the second's conditional UPDATE (WHERE version = 1)
   changes no row and the review is refused. This proves the explicit
   version check works without the lock. A free race without the lock is
   also run: SQLite may then refuse the loser with "database is locked"
   instead (it never waits when waiting could deadlock); either way
   exactly one review is written.
C. Two acceptances when the final category already equals the
   prediction (no column changes), with and without the lock: the
   version still increments exactly once.
D. A review racing an ordinary ticket edit, both orders, with and
   without the lock.
"""

import threading
from collections.abc import Callable
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.db.base import Base
from app.models import Ticket, User
from app.services import ticket_workflow
from app.services.ticket_workflow import (
    TicketVersionConflictError,
    edit_ticket,
    record_ai_feedback_with_result,
)


LOCK_TIMEOUT_SECONDS = 30
WAIT_SECONDS = 15
BLOCKED_CHECK_SECONDS = 0.5

LABELS = (
    "ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE",
    "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION",
)


class StubModel:
    """Thread-safe stand-in: every stored prediction is reproduced."""

    def check_prediction(self, **_):
        return SimpleNamespace(status="matched_current_model")

    def supported_labels(self):
        return LABELS


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------


@pytest.fixture
def file_engine(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'ai-feedback.db'}",
        connect_args={"check_same_thread": False, "timeout": LOCK_TIMEOUT_SECONDS},
    )

    @event.listens_for(engine, "connect")
    def _enforce_foreign_keys(dbapi_connection, _record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)

    yield engine

    engine.dispose()


def _world(engine, *, category: str | None = None) -> SimpleNamespace:
    """An admin, an agent and one suggested REFUND ticket assigned to the
    agent, at version 1."""

    with Session(engine) as db:
        admin = User(name="Admin", email="admin@example.test", password_hash="x", role="admin")
        agent = User(name="Agent", email="agent@example.test", password_hash="x", role="agent")
        customer = User(name="Customer", email="c@example.test", password_hash="x", role="customer")
        db.add_all([admin, agent, customer])
        db.flush()
        ticket = Ticket(
            title="Refund not received",
            description="I want my refund.",
            created_by_user_id=customer.id,
            assigned_to_user_id=agent.id,
            status="In Progress",
            category=category,
            predicted_category="REFUND",
            prediction_confidence=0.95,
            prediction_model_version="stub-1",
            prediction_min_confidence=0.7,
        )
        db.add(ticket)
        db.commit()

        return SimpleNamespace(
            engine=engine,
            admin=admin.id,
            agent=agent.id,
            ticket=ticket.id,
        )


@pytest.fixture
def world(file_engine) -> SimpleNamespace:
    return _world(file_engine)


@pytest.fixture
def world_matching(file_engine) -> SimpleNamespace:
    """The final category already equals the prediction."""

    return _world(file_engine, category="REFUND")


def _state(w: SimpleNamespace) -> dict:
    with w.engine.connect() as connection:
        ticket = connection.execute(
            text("SELECT category, priority, version, predicted_category, "
                 "prediction_confidence, prediction_model_version, "
                 "prediction_min_confidence FROM tickets WHERE id = :id"),
            {"id": w.ticket},
        ).one()
        reviews = connection.execute(
            text("SELECT decision, corrected_category, reviewer_user_id FROM "
                 "ticket_ai_feedback WHERE ticket_id = :id ORDER BY id"),
            {"id": w.ticket},
        ).all()
        integrity = connection.execute(text("PRAGMA integrity_check")).scalar_one()

    return {
        "category": ticket[0],
        "priority": ticket[1],
        "version": ticket[2],
        "prediction": tuple(ticket[3:]),
        "reviews": [tuple(row) for row in reviews],
        "integrity": integrity,
    }


PREDICTION = ("REFUND", 0.95, "stub-1", 0.7)


# ---------------------------------------------------------------------------
# Operations, each in its own session/connection, all at version 1
# ---------------------------------------------------------------------------


def _review(w: SimpleNamespace, *, actor: str = "agent", decision: str = "accepted",
            category: str | None = None) -> Callable[[], object]:
    def run():
        with Session(w.engine) as db:
            result = record_ai_feedback_with_result(
                db,
                actor_id=getattr(w, actor),
                ticket_id=w.ticket,
                decision=decision,
                corrected_category=category,
                expected_version=1,
                category_model=StubModel(),
                current_min_confidence=0.7,
            )
            return (result.changed, result.ticket.version, result.resulting_category)

    return run


def _edit(w: SimpleNamespace) -> Callable[[], object]:
    def run():
        with Session(w.engine) as db:
            ticket = edit_ticket(
                db,
                actor_id=w.agent,
                ticket_id=w.ticket,
                updates={"category": "Manual", "priority": "High"},
                expected_version=1,
            )
            return ticket.version

    return run


# ---------------------------------------------------------------------------
# Race harnesses
# ---------------------------------------------------------------------------


def _start(operation: Callable[[], object], name: str) -> tuple[threading.Thread, dict]:
    outcome: dict = {}

    def run() -> None:
        try:
            outcome["result"] = operation()
        except Exception as error:  # recorded and asserted by the test
            outcome["error"] = error

    thread = threading.Thread(target=run, name=name, daemon=True)
    thread.start()

    return thread, outcome


def _race_with_lock(monkeypatch, first, second) -> tuple[dict, dict, bool]:
    """``first`` is held right after its locked reads (inside BEGIN
    IMMEDIATE); ``second`` starts and must wait for the lock."""

    holding, release = threading.Event(), threading.Event()
    state = {"first": True}
    guard = threading.Lock()
    original = ticket_workflow._lock_for_ticket_change

    def lock_then_hold(*args, **kwargs):
        result = original(*args, **kwargs)

        with guard:
            hold, state["first"] = state["first"], False

        if hold:
            holding.set()
            release.wait(WAIT_SECONDS)

        return result

    monkeypatch.setattr(ticket_workflow, "_lock_for_ticket_change", lock_then_hold)
    threads: list[threading.Thread] = []
    second_was_waiting = False

    try:
        first_thread, first_outcome = _start(first, "first")
        threads.append(first_thread)

        if not holding.wait(WAIT_SECONDS):
            raise AssertionError("the first operation never reached its lock")

        second_thread, second_outcome = _start(second, "second")
        threads.append(second_thread)
        second_thread.join(BLOCKED_CHECK_SECONDS)
        second_was_waiting = second_thread.is_alive()
    finally:
        release.set()

        for thread in threads:
            thread.join(WAIT_SECONDS)

    assert not any(thread.is_alive() for thread in threads)

    return first_outcome, second_outcome, second_was_waiting


def _without_lock(monkeypatch) -> dict:
    """Disable BEGIN IMMEDIATE; record the version each operation read."""

    monkeypatch.setattr(ticket_workflow, "_begin_serialised_change", lambda db: None)
    read: dict = {}
    original = ticket_workflow._lock_for_ticket_change

    def lock_and_record(*args, **kwargs):
        result = original(*args, **kwargs)
        read[threading.current_thread().name] = result.ticket.version
        return result

    monkeypatch.setattr(ticket_workflow, "_lock_for_ticket_change", lock_and_record)

    return read


def _stale_race_without_lock(monkeypatch, first, second) -> tuple[dict, dict, dict]:
    """Both read version 1; ``first`` then commits; only then does
    ``second`` continue with what it read (a stale write)."""

    read = _without_lock(monkeypatch)
    both_read = threading.Barrier(2, timeout=WAIT_SECONDS)
    first_done = threading.Event()
    recorded = ticket_workflow._lock_for_ticket_change

    def read_then_wait(*args, **kwargs):
        result = recorded(*args, **kwargs)
        both_read.wait()

        if threading.current_thread().name == "second":
            first_done.wait(WAIT_SECONDS)

        return result

    monkeypatch.setattr(ticket_workflow, "_lock_for_ticket_change", read_then_wait)

    first_thread, first_outcome = _start(first, "first")
    second_thread, second_outcome = _start(second, "second")
    first_thread.join(WAIT_SECONDS)
    first_done.set()
    second_thread.join(WAIT_SECONDS)

    assert not first_thread.is_alive() and not second_thread.is_alive()

    return first_outcome, second_outcome, read


def _free_race_without_lock(monkeypatch, first, second) -> tuple[dict, dict, dict]:
    """Both read version 1, then write at the same time."""

    read = _without_lock(monkeypatch)
    both_read = threading.Barrier(2, timeout=WAIT_SECONDS)
    recorded = ticket_workflow._lock_for_ticket_change

    def read_then_go(*args, **kwargs):
        result = recorded(*args, **kwargs)
        both_read.wait()
        return result

    monkeypatch.setattr(ticket_workflow, "_lock_for_ticket_change", read_then_go)

    first_thread, first_outcome = _start(first, "first")
    second_thread, second_outcome = _start(second, "second")
    first_thread.join(WAIT_SECONDS)
    second_thread.join(WAIT_SECONDS)

    assert not first_thread.is_alive() and not second_thread.is_alive()

    return first_outcome, second_outcome, read


def _assert_conflict(outcome: dict) -> None:
    assert isinstance(outcome.get("error"), TicketVersionConflictError), outcome


# ---------------------------------------------------------------------------
# A. With the lock
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first_kwargs", "second_kwargs", "expected"),
    [
        # Two identical acceptances: the second is stale, not idempotent.
        ({}, {"actor": "admin"}, ("REFUND", [("accepted", None, "agent")])),
        ({}, {"actor": "admin", "decision": "corrected", "category": "PAYMENT"},
         ("REFUND", [("accepted", None, "agent")])),
        ({"decision": "corrected", "category": "Technical issue"}, {"actor": "admin"},
         ("Technical issue", [("corrected", "Technical issue", "agent")])),
    ],
    ids=["accept-accept", "accept-correct", "correct-accept"],
)
def test_a_concurrent_reviews_with_the_lock(world, monkeypatch, first_kwargs, second_kwargs, expected) -> None:
    first, second, second_was_waiting = _race_with_lock(
        monkeypatch, _review(world, **first_kwargs), _review(world, **second_kwargs)
    )

    assert second_was_waiting, "the second review did not wait for the lock"
    assert first["result"][:2] == (True, 2)
    _assert_conflict(second)

    state = _state(world)
    category, reviews = expected

    assert state["category"] == category
    assert state["version"] == 2
    assert state["reviews"] == [(d, c, getattr(world, who)) for d, c, who in reviews]
    assert state["prediction"] == PREDICTION
    assert state["integrity"] == "ok"


# ---------------------------------------------------------------------------
# B. Without the lock: the conditional UPDATE alone
# ---------------------------------------------------------------------------


def test_b_stale_review_without_the_lock_is_refused_by_the_conditional_update(world, monkeypatch) -> None:
    first, second, read = _stale_race_without_lock(
        monkeypatch,
        _review(world),
        _review(world, actor="admin", decision="corrected", category="PAYMENT"),
    )

    # Both passed the version check on what they read (version 1)...
    assert read == {"first": 1, "second": 1}
    assert first["result"][:2] == (True, 2)
    # ...so only the conditional UPDATE could refuse the second.
    _assert_conflict(second)

    state = _state(world)

    assert (state["category"], state["version"]) == ("REFUND", 2)
    assert state["reviews"] == [("accepted", None, world.agent)]
    assert state["prediction"] == PREDICTION
    assert state["integrity"] == "ok"


def test_b_free_race_without_the_lock_writes_exactly_one_review(world, monkeypatch) -> None:
    first, second, read = _free_race_without_lock(
        monkeypatch,
        _review(world),
        _review(world, actor="admin", decision="corrected", category="PAYMENT"),
    )

    assert read == {"first": 1, "second": 1}

    outcomes = [first, second]
    winners = [o for o in outcomes if "result" in o]
    losers = [o for o in outcomes if "error" in o]

    assert len(winners) == 1 and len(losers) == 1
    # The loser is refused by the conditional UPDATE, or by SQLite itself
    # ("database is locked"), which is never reported as a version conflict.
    error = losers[0]["error"]
    assert isinstance(error, (TicketVersionConflictError, OperationalError)), error

    state = _state(world)

    assert state["version"] == 2
    assert len(state["reviews"]) == 1
    assert state["category"] == winners[0]["result"][2]
    assert state["prediction"] == PREDICTION
    assert state["integrity"] == "ok"


# ---------------------------------------------------------------------------
# C. Accepting when the category already equals the prediction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lock", ["with-lock", "without-lock"])
def test_c_accepting_an_unchanged_category_still_increments_once(world_matching, monkeypatch, lock) -> None:
    w = world_matching
    first_op, second_op = _review(w), _review(w, actor="admin")

    if lock == "with-lock":
        first, second, second_was_waiting = _race_with_lock(monkeypatch, first_op, second_op)
        assert second_was_waiting
    else:
        first, second, read = _stale_race_without_lock(monkeypatch, first_op, second_op)
        assert read == {"first": 1, "second": 1}

    assert first["result"] == (True, 2, "REFUND")
    _assert_conflict(second)

    state = _state(w)

    assert (state["category"], state["version"]) == ("REFUND", 2)
    assert state["reviews"] == [("accepted", None, w.agent)]
    assert state["integrity"] == "ok"


# ---------------------------------------------------------------------------
# D. A review racing an ordinary edit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lock", ["with-lock", "without-lock"])
@pytest.mark.parametrize("order", ["review-first", "edit-first"])
def test_d_review_versus_edit(world, monkeypatch, lock, order) -> None:
    review = _review(world, decision="corrected", category="PAYMENT")
    edit = _edit(world)
    first_op, second_op = (review, edit) if order == "review-first" else (edit, review)

    if lock == "with-lock":
        first, second, second_was_waiting = _race_with_lock(monkeypatch, first_op, second_op)
        assert second_was_waiting
    else:
        first, second, read = _stale_race_without_lock(monkeypatch, first_op, second_op)
        assert read == {"first": 1, "second": 1}

    assert "result" in first, first
    # A stale edit is refused by the ORM's version check (StaleDataError,
    # reported as a conflict); a stale review by its conditional UPDATE.
    _assert_conflict(second)

    state = _state(world)

    assert state["version"] == 2
    assert state["prediction"] == PREDICTION
    assert state["integrity"] == "ok"

    if order == "review-first":
        assert (state["category"], state["priority"]) == ("PAYMENT", "Medium")
        assert state["reviews"] == [("corrected", "PAYMENT", world.agent)]
    else:
        # The edit won: no review row, no partial review state.
        assert (state["category"], state["priority"]) == ("Manual", "High")
        assert state["reviews"] == []
