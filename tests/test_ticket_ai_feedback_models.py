"""TicketAIFeedback model and tickets.prediction_min_confidence (revision 0007 schema).

Uses conftest's in-memory SQLite session, with foreign keys enforced and
the schema created from ``Base.metadata``. resolveai.db is never used.
"""

import importlib.util
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import CheckConstraint, ForeignKeyConstraint, func, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.base import Base
from app.models import Ticket, TicketAIFeedback, User
from app.models.ticket_ai_feedback import (
    AI_FEEDBACK_ACCEPTED,
    AI_FEEDBACK_CORRECTED,
    AI_FEEDBACK_DECISIONS,
    PREDICTION_CHECK_STATUSES,
)


MIGRATION_0007 = (
    Path(__file__).resolve().parents[1]
    / "alembic"
    / "versions"
    / "0007_ticket_ai_feedback.py"
)


@pytest.fixture
def world(db_session: Session, create_user: Callable[..., User]) -> SimpleNamespace:
    customer = create_user(email="owner@example.test", role="customer")
    agent = create_user(email="helper@example.test", role="agent")

    ticket = Ticket(
        title="Refund not received",
        description="I want my refund.",
        creator=customer,
        predicted_category="REFUND",
        prediction_confidence=0.95,
        prediction_model_version="bitext-char-lr-2026.11.16",
        prediction_min_confidence=0.7,
        assigned_to_user_id=agent.id,
    )
    db_session.add(ticket)
    db_session.commit()

    return SimpleNamespace(db=db_session, customer=customer, agent=agent, ticket=ticket)


def _review(world: SimpleNamespace, **overrides) -> TicketAIFeedback:
    values = {
        "ticket": world.ticket,
        "reviewer": world.agent,
        "decision": AI_FEEDBACK_ACCEPTED,
        "predicted_category": "REFUND",
        "prediction_confidence": 0.95,
        "prediction_model_version": "bitext-char-lr-2026.11.16",
        "prediction_min_confidence": 0.7,
        "review_min_confidence": 0.7,
        "prediction_check": "matched_current_model",
    }
    values.update(overrides)
    return TicketAIFeedback(**values)


def test_constants_match_the_constraints() -> None:
    table = TicketAIFeedback.__table__
    checks = {
        constraint.name: str(constraint.sqltext)
        for constraint in table.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert AI_FEEDBACK_DECISIONS == ("accepted", "corrected")
    assert AI_FEEDBACK_CORRECTED == "corrected"

    for decision in AI_FEEDBACK_DECISIONS:
        assert f"'{decision}'" in checks["ck_ticket_ai_feedback_decision"]

    assert len(PREDICTION_CHECK_STATUSES) == 6

    for status in PREDICTION_CHECK_STATUSES:
        assert f"'{status}'" in checks["ck_ticket_ai_feedback_prediction_check"]


def test_model_constraints_match_the_migration() -> None:
    spec = importlib.util.spec_from_file_location("migration_0007", MIGRATION_0007)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    source = MIGRATION_0007.read_text(encoding="utf-8")

    table = TicketAIFeedback.__table__

    for constraint in table.constraints:
        if isinstance(constraint, (CheckConstraint, ForeignKeyConstraint)):
            assert f'name="{constraint.name}"' in source, constraint.name

    assert migration.TICKET_INDEX in {index.name for index in table.indexes}


def test_ticket_threshold_column_is_nullable_and_unindexed() -> None:
    column = Ticket.__table__.c.prediction_min_confidence

    assert column.nullable is True
    assert column.index is not True
    assert not column.constraints
    assert Base.metadata.tables["ticket_ai_feedback"] is TicketAIFeedback.__table__


def test_new_tickets_default_to_no_threshold(
    db_session: Session,
    create_user: Callable[..., User],
) -> None:
    customer = create_user(email="c@example.test", role="customer")
    ticket = Ticket(title="Hello", description="No prediction.", creator=customer)
    db_session.add(ticket)
    db_session.commit()

    assert ticket.prediction_min_confidence is None
    assert ticket.ai_feedback == []


def test_reviews_are_kept_in_order_and_linked(world: SimpleNamespace) -> None:
    first = _review(world)
    second = _review(
        world,
        decision=AI_FEEDBACK_CORRECTED,
        corrected_category="Technical issue",
        corrected_to_model_label=False,
    )
    world.db.add_all([first, second])
    world.db.commit()
    world.db.expire_all()

    ticket = world.db.get(Ticket, world.ticket.id)

    assert [review.id for review in ticket.ai_feedback] == sorted([first.id, second.id])
    assert ticket.ai_feedback[-1].decision == AI_FEEDBACK_CORRECTED
    assert ticket.ai_feedback[-1].reviewer.id == world.agent.id
    assert ticket.ai_feedback[0].created_at is not None
    # The ticket's prediction is untouched by its reviews.
    assert (ticket.predicted_category, ticket.prediction_confidence) == ("REFUND", 0.95)


def test_orm_enforces_the_decision_constraints(world: SimpleNamespace) -> None:
    world.db.add(_review(world, decision=AI_FEEDBACK_CORRECTED))
    with pytest.raises(IntegrityError):
        world.db.commit()

    world.db.rollback()


def test_deleting_a_ticket_deletes_its_reviews(world: SimpleNamespace) -> None:
    world.db.add_all([_review(world), _review(world)])
    world.db.commit()

    world.db.delete(world.ticket)
    world.db.commit()

    assert world.db.scalar(select(func.count()).select_from(TicketAIFeedback)) == 0


def test_no_reverse_collection_on_user() -> None:
    assert "ai_feedback" not in inspect(User).relationships
    assert "ai_feedback" in inspect(Ticket).relationships
