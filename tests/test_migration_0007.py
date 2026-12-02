"""Migration 0007: tickets.prediction_min_confidence and ticket_ai_feedback (Phase 13D).

Every test uses its own temporary SQLite file; the development database
is never opened.
"""

import importlib.util
import sqlite3
from pathlib import Path

import pytest
from alembic import command
from sqlalchemy import create_engine

from app.db.migrations import build_reference_schema, get_alembic_config, sqlite_url
from app.db.schema_inspection import compare_schemas, describe_schema


MIGRATION_0007 = (
    Path(__file__).resolve().parents[1]
    / "alembic"
    / "versions"
    / "0007_ticket_ai_feedback.py"
)

OTHER_TABLES = ("users", "ticket_events", "ticket_messages", "notifications", "revoked_tokens")

FEEDBACK_COLUMNS = (
    "ticket_id, reviewer_user_id, decision, corrected_category, "
    "corrected_to_model_label, predicted_category, prediction_confidence, "
    "prediction_model_version, prediction_min_confidence, "
    "review_min_confidence, prediction_check, created_at"
)

T = "'2026-12-01 10:00:00.000000'"


def _config(path: Path):
    return get_alembic_config(sqlite_url(path), configure_logging=False)


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _columns(path: Path, table: str) -> dict[str, tuple]:
    with _connect(path) as connection:
        return {
            row[1]: (row[2], bool(row[3]), row[4])
            for row in connection.execute(f"PRAGMA table_info({table})")
        }


def _tables(path: Path) -> set[str]:
    with _connect(path) as connection:
        return {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }


def _rows(path: Path, table: str) -> list[tuple]:
    with _connect(path) as connection:
        return connection.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()


def _revision(path: Path) -> list[str]:
    with _connect(path) as connection:
        return [row[0] for row in connection.execute("SELECT version_num FROM alembic_version")]


def _feedback(**overrides) -> dict:
    """A valid accepted review of ticket 1 by the agent."""

    values = {
        "ticket_id": 1,
        "reviewer_user_id": 2,
        "decision": "accepted",
        "corrected_category": None,
        "corrected_to_model_label": None,
        "predicted_category": "REFUND",
        "prediction_confidence": 0.95,
        "prediction_model_version": "bitext-char-lr-2026.11.16",
        "prediction_min_confidence": 0.7,
        "review_min_confidence": 0.7,
        "prediction_check": "matched_current_model",
    }
    values.update(overrides)
    return values


def _insert_feedback(connection: sqlite3.Connection, **overrides) -> None:
    values = _feedback(**overrides)
    connection.execute(
        f"INSERT INTO ticket_ai_feedback ({FEEDBACK_COLUMNS}) VALUES "
        f"(:ticket_id, :reviewer_user_id, :decision, :corrected_category, "
        f":corrected_to_model_label, :predicted_category, :prediction_confidence, "
        f":prediction_model_version, :prediction_min_confidence, "
        f":review_min_confidence, :prediction_check, {T})",
        values,
    )


@pytest.fixture
def database_0006(tmp_path: Path) -> Path:
    """A revision-0006 database with users, tickets, history and messages.

    Ticket 1: versioned prediction (Phase 13B); ticket 2: legacy prediction
    (NULL model version); ticket 3: no prediction.
    """

    path = tmp_path / "phase13c.db"
    command.upgrade(_config(path), "0006")

    with _connect(path) as connection:
        connection.executemany(
            "INSERT INTO users (id, name, email, password_hash, role, is_active, "
            "token_version, created_at) VALUES (?, ?, ?, 'x', ?, 1, 0, "
            "'2026-11-01 09:00:00.000000')",
            [
                (1, "Admin", "admin@example.test", "admin"),
                (2, "Agent", "agent@example.test", "agent"),
                (3, "Customer", "customer@example.test", "customer"),
            ],
        )
        connection.executemany(
            "INSERT INTO tickets (id, title, description, requester_name, "
            "predicted_category, category, prediction_confidence, priority, "
            "status, created_by_user_id, created_at, updated_at, "
            "assigned_to_user_id, assigned_at, version, prediction_model_version) "
            "VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, 3, '2026-11-30 10:00:00.000000', "
            "'2026-11-30 10:00:00.000000', ?, NULL, ?, ?)",
            [
                (1, "Refund", "Where is my refund?", "REFUND", None, 0.953, "High",
                 "In Progress", 2, 3, "bitext-char-lr-2026.11.16"),
                (2, "Refund", "Old refund ticket.", "REFUND", "REFUND", 0.6024, "Medium",
                 "Resolved", 2, 4, None),
                (3, "Hello", "No prediction.", None, None, None, "Low", "Open", None, 1, None),
            ],
        )
        connection.execute(
            "INSERT INTO ticket_events (ticket_id, event_type, actor_user_id, "
            "created_at) VALUES (1, 'created', 3, '2026-11-30 10:00:00.000000')"
        )
        connection.execute(
            "INSERT INTO ticket_messages (ticket_id, sender_user_id, sender_role, "
            "content, created_at) VALUES (1, 3, 'customer', 'Any news?', "
            "'2026-11-30 11:00:00.000000')"
        )
        connection.commit()

    return path


@pytest.fixture
def database_0007(database_0006: Path) -> Path:
    command.upgrade(_config(database_0006), "0007")
    return database_0006


# ---------------------------------------------------------------------------
# Upgrade
# ---------------------------------------------------------------------------


def test_revision_metadata() -> None:
    spec = importlib.util.spec_from_file_location("migration_0007", MIGRATION_0007)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    assert migration.revision == "0007"
    assert migration.down_revision == "0006"


def test_upgrade_adds_the_column_and_table_and_keeps_every_row(database_0006: Path) -> None:
    tickets_before = _rows(database_0006, "tickets")
    others_before = {table: _rows(database_0006, table) for table in OTHER_TABLES}

    command.upgrade(_config(database_0006), "0007")

    assert _revision(database_0006) == ["0007"]
    assert "ticket_ai_feedback" in _tables(database_0006)
    assert _columns(database_0006, "tickets")["prediction_min_confidence"] == ("FLOAT", False, None)

    # Existing tickets keep every value (including their predictions and
    # model versions) and receive NULL: no historical threshold is
    # backfilled, whatever the prediction's confidence.
    assert _rows(database_0006, "tickets") == [row + (None,) for row in tickets_before]

    for table, rows in others_before.items():
        assert _rows(database_0006, table) == rows

    # No review is inferred for any existing ticket, not even ticket 2
    # whose final category equals its prediction.
    assert _rows(database_0006, "ticket_ai_feedback") == []

    with _connect(database_0006) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_feedback_table_columns(database_0007: Path) -> None:
    assert _columns(database_0007, "ticket_ai_feedback") == {
        "id": ("INTEGER", True, None),
        "ticket_id": ("INTEGER", True, None),
        "reviewer_user_id": ("INTEGER", True, None),
        "decision": ("VARCHAR(20)", True, None),
        "corrected_category": ("VARCHAR(100)", False, None),
        "corrected_to_model_label": ("BOOLEAN", False, None),
        "predicted_category": ("VARCHAR(100)", True, None),
        "prediction_confidence": ("FLOAT", True, None),
        "prediction_model_version": ("VARCHAR(64)", False, None),
        "prediction_min_confidence": ("FLOAT", False, None),
        "review_min_confidence": ("FLOAT", True, None),
        "prediction_check": ("VARCHAR(40)", True, None),
        "created_at": ("DATETIME", True, None),
    }


def test_index_and_foreign_keys(database_0007: Path) -> None:
    with _connect(database_0007) as connection:
        indexes = {
            row[1]: [column[2] for column in connection.execute(f"PRAGMA index_info({row[1]})")]
            for row in connection.execute("PRAGMA index_list(ticket_ai_feedback)")
        }
        foreign_keys = {
            (row[2], row[3], row[4], row[6])
            for row in connection.execute("PRAGMA foreign_key_list(ticket_ai_feedback)")
        }
        ticket_indexes = [row[1] for row in connection.execute("PRAGMA index_list(tickets)")]

    assert indexes == {"ix_ticket_ai_feedback_ticket_id_id": ["ticket_id", "id"]}
    assert foreign_keys == {
        ("tickets", "ticket_id", "id", "CASCADE"),
        ("users", "reviewer_user_id", "id", "NO ACTION"),
    }
    # The new tickets column is never searched: no index.
    assert not [name for name in ticket_indexes if "prediction_min_confidence" in name]


def test_upgraded_schema_matches_the_models_and_keeps_ticket_constraints(
    database_0007: Path,
) -> None:
    engine = create_engine(sqlite_url(database_0007))

    try:
        assert compare_schemas(build_reference_schema("0007"), describe_schema(engine)) == []
    finally:
        engine.dispose()

    # tickets was not rebuilt: its CHECK constraints still apply.
    with _connect(database_0007) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE tickets SET priority = 'Critical' WHERE id = 1")


def test_new_tickets_can_store_a_threshold(database_0007: Path) -> None:
    with _connect(database_0007) as connection:
        connection.execute("UPDATE tickets SET prediction_min_confidence = 0.7 WHERE id = 1")
        connection.commit()
        value = connection.execute(
            "SELECT prediction_min_confidence FROM tickets WHERE id = 1"
        ).fetchone()

    assert value == (0.7,)


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"decision": "corrected", "corrected_category": "PAYMENT", "corrected_to_model_label": 1},
        {"decision": "corrected", "corrected_category": "Technical issue", "corrected_to_model_label": 0},
        {"prediction_model_version": None, "prediction_min_confidence": None,
         "prediction_check": "model_version_unknown"},
        {"prediction_confidence": 0.0, "review_min_confidence": 0.0},
        {"prediction_confidence": 1.0, "prediction_min_confidence": 1.0, "review_min_confidence": 1.0},
        *[{"prediction_check": status} for status in (
            "matched_current_model", "different_current_prediction", "model_version_unknown",
            "model_version_different", "model_unavailable", "check_failed",
        )],
    ],
)
def test_valid_reviews_are_accepted(database_0007: Path, values: dict) -> None:
    with _connect(database_0007) as connection:
        _insert_feedback(connection, **values)
        connection.commit()

    assert len(_rows(database_0007, "ticket_ai_feedback")) == 1


@pytest.mark.parametrize(
    ("values", "constraint"),
    [
        ({"decision": "rejected"}, "decision"),
        ({"decision": "ACCEPTED"}, "decision"),
        ({"decision": None}, "NOT NULL"),
        ({"corrected_category": "PAYMENT"}, "corrected_category"),
        ({"decision": "corrected", "corrected_to_model_label": 1}, "corrected_category"),
        ({"decision": "corrected", "corrected_category": "", "corrected_to_model_label": 0},
         "corrected_category"),
        ({"decision": "corrected", "corrected_category": "   ", "corrected_to_model_label": 0},
         "corrected_category"),
        ({"corrected_to_model_label": 1}, "corrected_to_model_label"),
        ({"decision": "corrected", "corrected_category": "PAYMENT"}, "corrected_to_model_label"),
        ({"prediction_check": "unsupported_model"}, "prediction_check"),
        ({"prediction_check": "text_changed"}, "prediction_check"),
        ({"prediction_check": None}, "NOT NULL"),
        ({"prediction_confidence": 1.5}, "prediction_confidence"),
        ({"prediction_confidence": -0.1}, "prediction_confidence"),
        ({"prediction_confidence": None}, "NOT NULL"),
        ({"prediction_min_confidence": 1.01}, "prediction_min_confidence"),
        ({"prediction_min_confidence": -0.5}, "prediction_min_confidence"),
        ({"review_min_confidence": 2.0}, "review_min_confidence"),
        ({"review_min_confidence": None}, "NOT NULL"),
        ({"predicted_category": None}, "NOT NULL"),
    ],
)
def test_invalid_reviews_are_rejected(database_0007: Path, values: dict, constraint: str) -> None:
    with _connect(database_0007) as connection:
        with pytest.raises(sqlite3.IntegrityError, match=constraint):
            _insert_feedback(connection, **values)

    assert _rows(database_0007, "ticket_ai_feedback") == []


@pytest.mark.parametrize("values", [{"ticket_id": 99}, {"reviewer_user_id": 99}])
def test_reviews_must_reference_existing_rows(database_0007: Path, values: dict) -> None:
    with _connect(database_0007) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            _insert_feedback(connection, **values)


def test_reviews_are_deleted_with_their_ticket_only(database_0007: Path) -> None:
    with _connect(database_0007) as connection:
        _insert_feedback(connection)
        _insert_feedback(connection, decision="corrected", corrected_category="PAYMENT",
                         corrected_to_model_label=1)
        _insert_feedback(connection, ticket_id=2, prediction_model_version=None,
                         prediction_min_confidence=None, prediction_check="model_version_unknown")
        connection.commit()

        connection.execute("DELETE FROM tickets WHERE id = 1")
        connection.commit()

        remaining = connection.execute("SELECT ticket_id FROM ticket_ai_feedback").fetchall()

    assert remaining == [(2,)]


def test_reviewers_cannot_be_deleted_while_referenced(database_0007: Path) -> None:
    with _connect(database_0007) as connection:
        _insert_feedback(connection)
        connection.commit()

        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            connection.execute("DELETE FROM users WHERE id = 2")


# ---------------------------------------------------------------------------
# Downgrade
# ---------------------------------------------------------------------------


def test_downgrade_restores_0006_and_upgrades_again(database_0006: Path) -> None:
    tickets_before = _rows(database_0006, "tickets")
    others_before = {table: _rows(database_0006, table) for table in OTHER_TABLES}
    reference_0006 = build_reference_schema("0006")
    config = _config(database_0006)

    command.upgrade(config, "0007")

    with _connect(database_0006) as connection:
        connection.execute("UPDATE tickets SET prediction_min_confidence = 0.7 WHERE id = 1")
        _insert_feedback(connection)
        connection.commit()

    command.downgrade(config, "0006")

    assert _revision(database_0006) == ["0006"]
    assert "ticket_ai_feedback" not in _tables(database_0006)
    assert "prediction_min_confidence" not in _columns(database_0006, "tickets")
    # Everything else is exactly as before the upgrade.
    assert _rows(database_0006, "tickets") == tickets_before

    for table, rows in others_before.items():
        assert _rows(database_0006, table) == rows

    engine = create_engine(sqlite_url(database_0006))

    try:
        assert compare_schemas(reference_0006, describe_schema(engine)) == []
    finally:
        engine.dispose()

    with _connect(database_0006) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []

    command.upgrade(config, "0007")

    assert _revision(database_0006) == ["0007"]
    # Upgrading again does not restore discarded values: still no backfill.
    assert _rows(database_0006, "tickets") == [row + (None,) for row in tickets_before]
    assert _rows(database_0006, "ticket_ai_feedback") == []


def test_offline_sql_does_not_rebuild_tickets(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    config = _config(tmp_path / "never-created.db")

    command.upgrade(config, "0006:0007", sql=True)
    command.downgrade(config, "0007:0006", sql=True)
    output = capsys.readouterr().out

    assert "ALTER TABLE tickets ADD COLUMN prediction_min_confidence FLOAT" in output
    assert "CREATE TABLE ticket_ai_feedback" in output
    assert "CREATE INDEX ix_ticket_ai_feedback_ticket_id_id" in output
    assert "DROP TABLE ticket_ai_feedback" in output
    assert "ALTER TABLE tickets DROP COLUMN prediction_min_confidence" in output
    assert "_alembic_tmp" not in output
    # No backfill statement of any kind.
    assert "UPDATE tickets" not in output
    assert not (tmp_path / "never-created.db").exists()
