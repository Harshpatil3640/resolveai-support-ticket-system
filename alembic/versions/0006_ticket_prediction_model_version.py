"""Add tickets.prediction_model_version.

* ``tickets.prediction_model_version``: nullable ``VARCHAR(64)``, the
  version (from the model manifest) of the AI model that produced the
  ticket's ``predicted_category`` and ``prediction_confidence``.

Existing rows receive NULL: their predictions were made before model
versions were recorded, and are left exactly as they are. No index: the
column is only read together with its ticket, never searched.

SQLite strategy. Upgrade uses a native ``ALTER TABLE ... ADD COLUMN`` (a
nullable column without a default), so the ``tickets`` table is not
rebuilt and its CHECK constraints, foreign keys and indexes are
untouched. Downgrade uses a native ``ALTER TABLE ... DROP COLUMN`` (SQLite
3.35 or later; Python 3.12 ships a newer SQLite), which is permitted
because the column has no index, constraint or foreign key; again no
rebuild, so nothing depends on reflecting CHECK constraints. Downgrade
discards the recorded model versions only.

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "0006"
down_revision: str | Sequence[str] | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


COLUMN = "prediction_model_version"


def upgrade() -> None:
    op.add_column(
        "tickets",
        sa.Column(COLUMN, sa.String(length=64), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("tickets", COLUMN)
