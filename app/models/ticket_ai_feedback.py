from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.ticket import Ticket
    from app.models.user import User


# A staff member's explicit decision about a ticket's AI suggestion.
AI_FEEDBACK_ACCEPTED = "accepted"
AI_FEEDBACK_CORRECTED = "corrected"

AI_FEEDBACK_DECISIONS: tuple[str, ...] = (
    AI_FEEDBACK_ACCEPTED,
    AI_FEEDBACK_CORRECTED,
)

# What could be established about the stored prediction at review time
# (Phase 13D design, section 5). Never a claim that the text was edited.
PREDICTION_CHECK_MATCHED_CURRENT_MODEL = "matched_current_model"
PREDICTION_CHECK_DIFFERENT_CURRENT_PREDICTION = "different_current_prediction"
PREDICTION_CHECK_MODEL_VERSION_UNKNOWN = "model_version_unknown"
PREDICTION_CHECK_MODEL_VERSION_DIFFERENT = "model_version_different"
PREDICTION_CHECK_MODEL_UNAVAILABLE = "model_unavailable"
PREDICTION_CHECK_FAILED = "check_failed"

PREDICTION_CHECK_STATUSES: tuple[str, ...] = (
    PREDICTION_CHECK_MATCHED_CURRENT_MODEL,
    PREDICTION_CHECK_DIFFERENT_CURRENT_PREDICTION,
    PREDICTION_CHECK_MODEL_VERSION_UNKNOWN,
    PREDICTION_CHECK_MODEL_VERSION_DIFFERENT,
    PREDICTION_CHECK_MODEL_UNAVAILABLE,
    PREDICTION_CHECK_FAILED,
)


class TicketAIFeedback(Base):
    """One explicit staff review of a ticket's AI category suggestion.

    Append-only: a row is inserted for each recorded decision and is never
    updated. A ticket's current review is its row with the highest ``id``;
    earlier rows are the history of changed decisions. A ticket without
    rows has not been reviewed, whatever its final category is.

    The prediction columns copy the ticket's stored prediction at review
    time, so a row stays self-contained. ``prediction_min_confidence`` is
    NULL for a historical prediction (made before the prediction-time
    threshold was recorded); ``review_min_confidence`` is the threshold in
    force when the review was made. The resulting category is derived:
    ``predicted_category`` when accepted, ``corrected_category`` when
    corrected.

    Rows hold IDs, fixed codes, category labels and numbers only: never
    ticket text. They are deleted with their ticket
    (``ON DELETE CASCADE``); users are never deleted.

    The CHECK constraints and index below must match migration 0007
    exactly.
    """

    __tablename__ = "ticket_ai_feedback"

    __table_args__ = (
        CheckConstraint(
            "decision IN ('accepted', 'corrected')",
            name="ck_ticket_ai_feedback_decision",
        ),
        # A correction names its category (not blank); an acceptance
        # names none.
        CheckConstraint(
            "(decision = 'accepted' AND corrected_category IS NULL) OR "
            "(decision = 'corrected' AND corrected_category IS NOT NULL "
            "AND length(trim(corrected_category)) > 0)",
            name="ck_ticket_ai_feedback_corrected_category",
        ),
        CheckConstraint(
            "(decision = 'accepted' AND corrected_to_model_label IS NULL) OR "
            "(decision = 'corrected' AND corrected_to_model_label IS NOT NULL)",
            name="ck_ticket_ai_feedback_corrected_to_model_label",
        ),
        CheckConstraint(
            "prediction_check IN ('matched_current_model', "
            "'different_current_prediction', 'model_version_unknown', "
            "'model_version_different', 'model_unavailable', 'check_failed')",
            name="ck_ticket_ai_feedback_prediction_check",
        ),
        CheckConstraint(
            "prediction_confidence >= 0 AND prediction_confidence <= 1",
            name="ck_ticket_ai_feedback_prediction_confidence",
        ),
        CheckConstraint(
            "prediction_min_confidence IS NULL OR "
            "(prediction_min_confidence >= 0 AND prediction_min_confidence <= 1)",
            name="ck_ticket_ai_feedback_prediction_min_confidence",
        ),
        CheckConstraint(
            "review_min_confidence >= 0 AND review_min_confidence <= 1",
            name="ck_ticket_ai_feedback_review_min_confidence",
        ),
        # A ticket's reviews in order (the current one is the last), and
        # the ticket-delete cascade.
        Index(
            "ix_ticket_ai_feedback_ticket_id_id",
            "ticket_id",
            "id",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
    )

    ticket_id: Mapped[int] = mapped_column(
        ForeignKey(
            "tickets.id",
            name="fk_ticket_ai_feedback_ticket_id_tickets",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    reviewer_user_id: Mapped[int] = mapped_column(
        ForeignKey(
            "users.id",
            name="fk_ticket_ai_feedback_reviewer_user_id_users",
        ),
        nullable=False,
    )

    decision: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    corrected_category: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    # For a correction: whether the new category is one of the model's
    # labels. NULL for an acceptance.
    corrected_to_model_label: Mapped[bool | None] = mapped_column(
        Boolean,
        nullable=True,
    )

    predicted_category: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    prediction_confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    prediction_model_version: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    prediction_min_confidence: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    review_min_confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    prediction_check: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    ticket: Mapped[Ticket] = relationship(
        back_populates="ai_feedback",
    )

    # No reverse collection is kept on User.
    reviewer: Mapped[User] = relationship(
        foreign_keys=[reviewer_user_id],
    )
