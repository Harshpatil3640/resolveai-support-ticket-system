"""Add tickets.prediction_min_confidence and the ticket_ai_feedback table.

* ``tickets.prediction_min_confidence``: nullable ``FLOAT``, the AI
  suggestion threshold in force when the ticket's prediction was stored.
  Existing rows receive NULL and are NOT backfilled: the threshold of
  those historical predictions was never recorded, so it is unknown.
* ``ticket_ai_feedback``: append-only explicit staff reviews (accepted or
  corrected) of a ticket's AI suggestion. A ticket's current review is
  its row with the highest ``id``.

  - ``ticket_id`` references ``tickets.id`` with ``ON DELETE CASCADE``
    (``fk_ticket_ai_feedback_ticket_id_tickets``); ``reviewer_user_id``
    references ``users.id`` (``fk_ticket_ai_feedback_reviewer_user_id_users``).
  - Named CHECK constraints: the decision is known; a correction names a
    non-blank category and records whether it is a model label, an
    acceptance names neither; the prediction check status is known; the
    confidence values lie in 0..1.
  - Index ``ix_ticket_ai_feedback_ticket_id_id``: a ticket's reviews in
    order, and the ticket-delete cascade.

No review is created for existing tickets: they are unreviewed.

SQLite strategy. The column is added with a native ``ALTER TABLE ... ADD
COLUMN`` (nullable, no default, no constraint), so ``tickets`` is not
rebuilt and its CHECK constraints, foreign keys and indexes are untouched;
every other table only gains a reference from the new table. The new
table references existing tables only, so the migration runs the same
with or without foreign-key enforcement. Downgrade drops the index and the
table (discarding every review), then drops the column with a native
``ALTER TABLE ... DROP COLUMN`` (SQLite 3.35 or later; permitted because
the column has no index, constraint or foreign key), discarding the
recorded prediction-time thresholds. Nothing else changes.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "0007"
down_revision: str | Sequence[str] | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


COLUMN = "prediction_min_confidence"
TABLE = "ticket_ai_feedback"
TICKET_INDEX = "ix_ticket_ai_feedback_ticket_id_id"


def upgrade() -> None:
    op.add_column(
        "tickets",
        sa.Column(COLUMN, sa.Float(), nullable=True),
    )

    op.create_table(
        TABLE,
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("ticket_id", sa.Integer(), nullable=False),
        sa.Column("reviewer_user_id", sa.Integer(), nullable=False),
        sa.Column("decision", sa.String(length=20), nullable=False),
        sa.Column("corrected_category", sa.String(length=100), nullable=True),
        sa.Column("corrected_to_model_label", sa.Boolean(), nullable=True),
        sa.Column("predicted_category", sa.String(length=100), nullable=False),
        sa.Column("prediction_confidence", sa.Float(), nullable=False),
        sa.Column("prediction_model_version", sa.String(length=64), nullable=True),
        sa.Column("prediction_min_confidence", sa.Float(), nullable=True),
        sa.Column("review_min_confidence", sa.Float(), nullable=False),
        sa.Column("prediction_check", sa.String(length=40), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "decision IN ('accepted', 'corrected')",
            name="ck_ticket_ai_feedback_decision",
        ),
        sa.CheckConstraint(
            "(decision = 'accepted' AND corrected_category IS NULL) OR "
            "(decision = 'corrected' AND corrected_category IS NOT NULL "
            "AND length(trim(corrected_category)) > 0)",
            name="ck_ticket_ai_feedback_corrected_category",
        ),
        sa.CheckConstraint(
            "(decision = 'accepted' AND corrected_to_model_label IS NULL) OR "
            "(decision = 'corrected' AND corrected_to_model_label IS NOT NULL)",
            name="ck_ticket_ai_feedback_corrected_to_model_label",
        ),
        sa.CheckConstraint(
            "prediction_check IN ('matched_current_model', "
            "'different_current_prediction', 'model_version_unknown', "
            "'model_version_different', 'model_unavailable', 'check_failed')",
            name="ck_ticket_ai_feedback_prediction_check",
        ),
        sa.CheckConstraint(
            "prediction_confidence >= 0 AND prediction_confidence <= 1",
            name="ck_ticket_ai_feedback_prediction_confidence",
        ),
        sa.CheckConstraint(
            "prediction_min_confidence IS NULL OR "
            "(prediction_min_confidence >= 0 AND prediction_min_confidence <= 1)",
            name="ck_ticket_ai_feedback_prediction_min_confidence",
        ),
        sa.CheckConstraint(
            "review_min_confidence >= 0 AND review_min_confidence <= 1",
            name="ck_ticket_ai_feedback_review_min_confidence",
        ),
        sa.ForeignKeyConstraint(
            ["ticket_id"],
            ["tickets.id"],
            name="fk_ticket_ai_feedback_ticket_id_tickets",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["reviewer_user_id"],
            ["users.id"],
            name="fk_ticket_ai_feedback_reviewer_user_id_users",
        ),
    )
    op.create_index(
        TICKET_INDEX,
        TABLE,
        ["ticket_id", "id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(TICKET_INDEX, table_name=TABLE)
    op.drop_table(TABLE)
    op.drop_column("tickets", COLUMN)
